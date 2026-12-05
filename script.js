(() => {
  'use strict';

  // =========================================================================
  // 1. SHARED PURE-JS DSP CORES (USED IN BOTH AUDIOWORKLETS & OFFLINE EXPORT)
  // =========================================================================

  // --- Shared DF2T Biquad Filter Core (Lowpass, Highpass, Peaking, Bandpass, Highshelf) ---
  const BIQUAD_DF2T_SRC = `
    class BiquadDF2T {
      constructor(type, freq, Q, gainDb, sr) {
        this.b0 = 1; this.b1 = 0; this.b2 = 0; this.a1 = 0; this.a2 = 0;
        this.z1L = 0; this.z2L = 0;
        this.z1R = 0; this.z2R = 0;
        this.setCoeffs(type, freq, Q, gainDb, sr);
      }

      setCoeffs(type, freq, Q, gainDb, sr) {
        const clampedFreq = Math.max(5.0, Math.min(sr * 0.48, freq));
        const w0 = (2.0 * Math.PI * clampedFreq) / sr;
        const cosW = Math.cos(w0);
        const sinW = Math.sin(w0);
        const alpha = sinW / (2.0 * Math.max(0.05, Q));
        let b0 = 1, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0;

        if (type === 'lowpass') {
          b0 = (1.0 - cosW) * 0.5;
          b1 = 1.0 - cosW;
          b2 = (1.0 - cosW) * 0.5;
          a0 = 1.0 + alpha;
          a1 = -2.0 * cosW;
          a2 = 1.0 - alpha;
        } else if (type === 'highpass') {
          b0 = (1.0 + cosW) * 0.5;
          b1 = -(1.0 + cosW);
          b2 = (1.0 + cosW) * 0.5;
          a0 = 1.0 + alpha;
          a1 = -2.0 * cosW;
          a2 = 1.0 - alpha;
        } else if (type === 'peaking') {
          const A = Math.pow(10.0, gainDb / 40.0);
          b0 = 1.0 + alpha * A;
          b1 = -2.0 * cosW;
          b2 = 1.0 - alpha * A;
          a0 = 1.0 + alpha / A;
          a1 = -2.0 * cosW;
          a2 = 1.0 - alpha / A;
        } else if (type === 'bandpass') {
          b0 = alpha;
          b1 = 0.0;
          b2 = -alpha;
          a0 = 1.0 + alpha;
          a1 = -2.0 * cosW;
          a2 = 1.0 - alpha;
        } else if (type === 'highshelf') {
          const A = Math.pow(10.0, gainDb / 40.0);
          const twoSqrtAAlpha = 2.0 * Math.sqrt(A) * alpha;
          b0 = A * ((A + 1.0) + (A - 1.0) * cosW + twoSqrtAAlpha);
          b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosW);
          b2 = A * ((A + 1.0) + (A - 1.0) * cosW - twoSqrtAAlpha);
          a0 = (A + 1.0) - (A - 1.0) * cosW + twoSqrtAAlpha;
          a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosW);
          a2 = (A + 1.0) - (A - 1.0) * cosW - twoSqrtAAlpha;
        }

        this.b0 = b0 / a0;
        this.b1 = b1 / a0;
        this.b2 = b2 / a0;
        this.a1 = a1 / a0;
        this.a2 = a2 / a0;
      }

      procL(x) {
        let y = this.b0 * x + this.z1L;
        let z1 = this.b1 * x - this.a1 * y + this.z2L;
        let z2 = this.b2 * x - this.a2 * y;
        if (!(y === y)) y = 0.0;
        if (Math.abs(z1) < 1e-24 || !(z1 === z1)) z1 = 0.0;
        if (Math.abs(z2) < 1e-24 || !(z2 === z2)) z2 = 0.0;
        this.z1L = z1;
        this.z2L = z2;
        return y;
      }

      procR(x) {
        let y = this.b0 * x + this.z1R;
        let z1 = this.b1 * x - this.a1 * y + this.z2R;
        let z2 = this.b2 * x - this.a2 * y;
        if (!(y === y)) y = 0.0;
        if (Math.abs(z1) < 1e-24 || !(z1 === z1)) z1 = 0.0;
        if (Math.abs(z2) < 1e-24 || !(z2 === z2)) z2 = 0.0;
        this.z1R = z1;
        this.z2R = z2;
        return y;
      }
    }
  `;

  // --- Stage 0: Input Conditioning & Real-Time Cubic Hermite Peak De-Clipper ---
  const INPUT_CONDITIONER_CORE_SRC = `
    class InputConditionerCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        this.lookahead = Math.min(48, Math.max(16, Math.round(0.001 * this.sr)));
        this.size = 64;
        this.mask = 63;
        this.bufL = new Float32Array(this.size);
        this.bufR = new Float32Array(this.size);
        this.clipFlagsL = new Uint8Array(this.size);
        this.clipFlagsR = new Uint8Array(this.size);
        this.wp = 0;
        this.prevInL = 0.0;
        this.prevInR = 0.0;

        this.dcCoef = Math.exp(-2.0 * Math.PI * 12.0 / this.sr);
        this.dcXL = 0.0; this.dcYL = 0.0;
        this.dcXR = 0.0; this.dcYR = 0.0;

        this.declipMix = 0.0;
        this.paramCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
        this.makeupSmooth = 1.0;
        this.makeupAtk = 1.0 - Math.exp(-1.0 / (0.002 * this.sr));
        this.makeupRel = 1.0 - Math.exp(-1.0 / (0.120 * this.sr));
        this.clipEvents = 0;
        this.headroom = 0.5; // -6.02 dBFS exact power-of-2 working headroom
      }

      declipAt(buf, flags, rp) {
        if (!flags[rp]) return buf[rp];
        const mask = this.mask;
        const maxBack = 14;
        const maxFwd = Math.max(2, this.lookahead - 2);
        let back = 0;
        while (back < maxBack && flags[(rp - back - 1) & mask]) back++;
        let fwd = 0;
        while (fwd < maxFwd && flags[(rp + fwd + 1) & mask]) fwd++;
        const runLen = back + 1 + fwd;
        if (runLen < 2) return buf[rp];

        const t0 = (rp - back - 1) & mask;
        const t1 = (rp + fwd + 1) & mask;
        const y0 = buf[t0];
        const y1 = buf[t1];
        const m0 = y0 - buf[(t0 - 1) & mask];
        const m1 = buf[(t1 + 1) & mask] - y1;
        const span = runLen + 1;
        const u = (back + 1) / span;
        const u2 = u * u;
        const u3 = u2 * u;

        const h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        const h10 = u3 - 2.0 * u2 + u;
        const h01 = -2.0 * u3 + 3.0 * u2;
        const h11 = u3 - u2;
        let rec = h00 * y0 + h10 * span * m0 + h01 * y1 + h11 * span * m1;

        const edgePeak = Math.max(Math.abs(y0), Math.abs(y1), Math.abs(buf[rp]), 0.1);
        const clampMax = edgePeak * 2.0; // +6 dB stability guard
        if (rec > clampMax) rec = clampMax;
        else if (rec < -clampMax) rec = -clampMax;
        return rec;
      }

      processBlock(inL, inR, outL, outR, targetDeclip) {
        const len = outL.length;
        const mask = this.mask;
        const la = this.lookahead;
        const dcC = this.dcCoef;
        const hr = this.headroom;

        for (let i = 0; i < len; i++) {
          this.declipMix += this.paramCoef * (targetDeclip - this.declipMix);
          const xL = inL[i];
          const xR = inR[i];
          const axL = xL < 0 ? -xL : xL;
          const axR = xR < 0 ? -xR : xR;

          const cL = (axL >= 0.980 || (axL > 0.85 && Math.abs(xL - this.prevInL) < 1e-4)) ? 1 : 0;
          const cR = (axR >= 0.980 || (axR > 0.85 && Math.abs(xR - this.prevInR) < 1e-4)) ? 1 : 0;
          this.prevInL = xL;
          this.prevInR = xR;
          if (cL || cR) this.clipEvents++;

          this.bufL[this.wp] = xL;
          this.bufR[this.wp] = xR;
          this.clipFlagsL[this.wp] = cL;
          this.clipFlagsR[this.wp] = cR;

          const rp = (this.wp - la) & mask;
          this.wp = (this.wp + 1) & mask;

          const rawL = this.bufL[rp];
          const rawR = this.bufR[rp];

          if (this.declipMix <= 0.0005 && targetDeclip <= 0.0005) {
            outL[i] = rawL * hr;
            outR[i] = rawR * hr;
            continue;
          }

          let decL = this.declipAt(this.bufL, this.clipFlagsL, rp);
          let decR = this.declipAt(this.bufR, this.clipFlagsR, rp);

          const dcOutL = decL - this.dcXL + dcC * this.dcYL;
          this.dcXL = decL; this.dcYL = Math.abs(dcOutL) > 1e-20 ? dcOutL : 0.0;
          const dcOutR = decR - this.dcXR + dcC * this.dcYR;
          this.dcXR = decR; this.dcYR = Math.abs(dcOutR) > 1e-20 ? dcOutR : 0.0;

          const pk = Math.max(Math.abs(dcOutL), Math.abs(dcOutR), 1.0);
          const targetScale = pk > 1.0 ? (0.98 / pk) : 1.0;
          this.makeupSmooth += (targetScale < this.makeupSmooth ? this.makeupAtk : this.makeupRel) * (targetScale - this.makeupSmooth);

          const restoredL = dcOutL * this.makeupSmooth;
          const restoredR = dcOutR * this.makeupSmooth;
          const m = this.declipMix;
          outL[i] = (rawL + (restoredL - rawL) * m) * hr;
          outR[i] = (rawR + (restoredR - rawR) * m) * hr;
        }
      }
    }
  `;

  // --- Stage 2B: Brainworx-style Side-Only LR4 110 Hz Sub-Bass Mono Maker ---
  const SUB_MONO_CORE_SRC = `
    ${BIQUAD_DF2T_SRC}
    class SubMonoMakerCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        const Q_BUTT = Math.SQRT1_2;
        this.sideHp1 = new BiquadDF2T('highpass', 110.0, Q_BUTT, 0, this.sr);
        this.sideHp2 = new BiquadDF2T('highpass', 110.0, Q_BUTT, 0, this.sr);
        this.mixSmooth = 0.0;
        this.paramCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
      }

      processBlock(inL, inR, outL, outR, targetMix) {
        const len = outL.length;
        if (targetMix <= 0.0005 && this.mixSmooth <= 0.0005) {
          for (let i = 0; i < len; i++) {
            outL[i] = inL[i];
            outR[i] = inR[i];
          }
          return;
        }
        const hp1 = this.sideHp1;
        const hp2 = this.sideHp2;
        const pCoef = this.paramCoef;
        for (let i = 0; i < len; i++) {
          this.mixSmooth += pCoef * (targetMix - this.mixSmooth);
          const xL = inL[i];
          const xR = inR[i];
          const mid = 0.5 * (xL + xR);
          const side = 0.5 * (xL - xR);
          const sideHi = hp2.procL(hp1.procL(side));
          const sOut = side + (sideHi - side) * this.mixSmooth;
          outL[i] = mid + sOut;
          outR[i] = mid - sOut;
        }
      }
    }
  `;

  // --- Stage 5B: ITU-R BS.1770-4 K-Weighted Loudness Meter Core (Live Short-Term & Offline Gated) ---
  const BS1770_CORE_SRC = `
    class BS1770LoudnessCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        // Stage 1: High-Shelf Pre-filter (BS.1770-4 exact bilinear design for any SR)
        const f1 = 1681.974450955533, G1 = 3.999843853973347, Q1 = 0.7071752369554196;
        const Vh = Math.pow(10.0, G1 / 20.0);
        const Vb = Math.pow(Vh, 0.4996667741545416);
        const K1 = Math.tan(Math.PI * f1 / this.sr);
        const d1 = 1.0 + K1 / Q1 + K1 * K1;
        this.s1 = {
          b0: (Vh + Vb * K1 / Q1 + K1 * K1) / d1,
          b1: (2.0 * (K1 * K1 - Vh)) / d1,
          b2: (Vh - Vb * K1 / Q1 + K1 * K1) / d1,
          a1: (2.0 * (K1 * K1 - 1.0)) / d1,
          a2: (1.0 - K1 / Q1 + K1 * K1) / d1,
          z1L: 0, z2L: 0, z1R: 0, z2R: 0
        };
        // Stage 2: RLB High-Pass
        const f2 = 38.13547087602444, Q2 = 0.5003270373238773;
        const K2 = Math.tan(Math.PI * f2 / this.sr);
        const d2 = 1.0 + K2 / Q2 + K2 * K2;
        this.s2 = {
          b0: 1.0 / d2,
          b1: -2.0 / d2,
          b2: 1.0 / d2,
          a1: (2.0 * (K2 * K2 - 1.0)) / d2,
          a2: (1.0 - K2 / Q2 + K2 * K2) / d2,
          z1L: 0, z2L: 0, z1R: 0, z2R: 0
        };

        this.stepLen = Math.max(1, Math.round(0.100 * this.sr));
        this.shortBlocks = new Float64Array(30); // 30 x 100ms = 3.0s Short-Term LUFS window
        this.fastBlocks = new Float64Array(4);   // 4 x 100ms = 400ms A/B match window
        this.stepAccum = 0.0;
        this.stepCount = 0;
        this.blockPtr = 0;
        this.shortSum = 0.0;
        this.fastSum = 0.0;
        this.shortTermLufs = -Infinity;
        this.fastRms = 0.0;
      }

      procFilter(f, xL, xR) {
        let yL = f.b0 * xL + f.z1L;
        let z1L = f.b1 * xL - f.a1 * yL + f.z2L;
        let z2L = f.b2 * xL - f.a2 * yL;
        if (!(yL === yL)) yL = 0.0;
        if (Math.abs(z1L) < 1e-24 || !(z1L === z1L)) z1L = 0.0;
        if (Math.abs(z2L) < 1e-24 || !(z2L === z2L)) z2L = 0.0;
        f.z1L = z1L; f.z2L = z2L;

        let yR = f.b0 * xR + f.z1R;
        let z1R = f.b1 * xR - f.a1 * yR + f.z2R;
        let z2R = f.b2 * xR - f.a2 * yR;
        if (!(yR === yR)) yR = 0.0;
        if (Math.abs(z1R) < 1e-24 || !(z1R === z1R)) z1R = 0.0;
        if (Math.abs(z2R) < 1e-24 || !(z2R === z2R)) z2R = 0.0;
        f.z1R = z1R; f.z2R = z2R;
        return yL * yL + yR * yR;
      }

      pushSample(xL, xR) {
        const y1L = this.s1.b0 * xL + this.s1.z1L;
        const s1z1L = this.s1.b1 * xL - this.s1.a1 * y1L + this.s1.z2L;
        const s1z2L = this.s1.b2 * xL - this.s1.a2 * y1L;
        this.s1.z1L = Math.abs(s1z1L) > 1e-24 ? s1z1L : 0.0;
        this.s1.z2L = Math.abs(s1z2L) > 1e-24 ? s1z2L : 0.0;

        const y1R = this.s1.b0 * xR + this.s1.z1R;
        const s1z1R = this.s1.b1 * xR - this.s1.a1 * y1R + this.s1.z2R;
        const s1z2R = this.s1.b2 * xR - this.s1.a2 * y1R;
        this.s1.z1R = Math.abs(s1z1R) > 1e-24 ? s1z1R : 0.0;
        this.s1.z2R = Math.abs(s1z2R) > 1e-24 ? s1z2R : 0.0;

        const y2L = this.s2.b0 * y1L + this.s2.z1L;
        const s2z1L = this.s2.b1 * y1L - this.s2.a1 * y2L + this.s2.z2L;
        const s2z2L = this.s2.b2 * y1L - this.s2.a2 * y2L;
        this.s2.z1L = Math.abs(s2z1L) > 1e-24 ? s2z1L : 0.0;
        this.s2.z2L = Math.abs(s2z2L) > 1e-24 ? s2z2L : 0.0;

        const y2R = this.s2.b0 * y1R + this.s2.z1R;
        const s2z1R = this.s2.b1 * y1R - this.s2.a1 * y2R + this.s2.z2R;
        const s2z2R = this.s2.b2 * y1R - this.s2.a2 * y2R;
        this.s2.z1R = Math.abs(s2z1R) > 1e-24 ? s2z1R : 0.0;
        this.s2.z2R = Math.abs(s2z2R) > 1e-24 ? s2z2R : 0.0;

        const e = y2L * y2L + y2R * y2R;
        this.stepAccum += e;
        this.stepCount++;
        if (this.stepCount >= this.stepLen) {
          const blk = this.stepAccum / this.stepCount;
          this.stepAccum = 0.0;
          this.stepCount = 0;

          const sIdx = this.blockPtr % 30;
          this.shortSum += blk - this.shortBlocks[sIdx];
          this.shortBlocks[sIdx] = blk;

          const fIdx = this.blockPtr % 4;
          this.fastSum += blk - this.fastBlocks[fIdx];
          this.fastBlocks[fIdx] = blk;

          this.blockPtr++;
          const nShort = Math.min(30, this.blockPtr);
          const meanShort = Math.max(0.0, this.shortSum / nShort);
          this.shortTermLufs = meanShort > 1e-11 ? (-0.691 + 10.0 * Math.log10(meanShort)) : -Infinity;

          const nFast = Math.min(4, this.blockPtr);
          const meanFast = Math.max(0.0, this.fastSum / nFast);
          this.fastRms = Math.sqrt(meanFast);
        }
      }

      static measureIntegratedLUFS(left, right, sampleRate) {
        const meter = new BS1770LoudnessCore(sampleRate);
        const len = left.length;
        const step = Math.max(1, Math.round(0.100 * sampleRate));
        const stepEnergies = [];
        let acc = 0.0, cnt = 0;
        for (let i = 0; i < len; i++) {
          const xL = left[i], xR = right[i];
          const y1L = meter.s1.b0 * xL + meter.s1.z1L;
          meter.s1.z1L = meter.s1.b1 * xL - meter.s1.a1 * y1L + meter.s1.z2L;
          meter.s1.z2L = meter.s1.b2 * xL - meter.s1.a2 * y1L;
          const y1R = meter.s1.b0 * xR + meter.s1.z1R;
          meter.s1.z1R = meter.s1.b1 * xR - meter.s1.a1 * y1R + meter.s1.z2R;
          meter.s1.z2R = meter.s1.b2 * xR - meter.s1.a2 * y1R;
          const y2L = meter.s2.b0 * y1L + meter.s2.z1L;
          meter.s2.z1L = meter.s2.b1 * y1L - meter.s2.a1 * y2L + meter.s2.z2L;
          meter.s2.z2L = meter.s2.b2 * y1L - meter.s2.a2 * y2L;
          const y2R = meter.s2.b0 * y1R + meter.s2.z1R;
          meter.s2.z1R = meter.s2.b1 * y1R - meter.s2.a1 * y2R + meter.s2.z2R;
          meter.s2.z2R = meter.s2.b2 * y1R - meter.s2.a2 * y2R;
          acc += y2L * y2L + y2R * y2R;
          cnt++;
          if (cnt >= step) {
            stepEnergies.push(acc / cnt);
            acc = 0.0;
            cnt = 0;
          }
        }
        if (cnt > step * 0.25) stepEnergies.push(acc / cnt);
        if (stepEnergies.length < 4) {
          const tot = stepEnergies.reduce((a, b) => a + b, 0) / Math.max(1, stepEnergies.length);
          return tot > 1e-11 ? (-0.691 + 10.0 * Math.log10(tot)) : -Infinity;
        }
        const blockZ = [];
        for (let i = 0; i <= stepEnergies.length - 4; i++) {
          blockZ.push(0.25 * (stepEnergies[i] + stepEnergies[i + 1] + stepEnergies[i + 2] + stepEnergies[i + 3]));
        }
        const absThresh = Math.pow(10.0, (-70.0 + 0.691) / 10.0);
        let absSum = 0.0, absCount = 0;
        for (let i = 0; i < blockZ.length; i++) {
          if (blockZ[i] > absThresh) { absSum += blockZ[i]; absCount++; }
        }
        if (absCount === 0) return -Infinity;
        const ungatedL = -0.691 + 10.0 * Math.log10(absSum / absCount);
        const relThresh = Math.pow(10.0, (ungatedL - 10.0 + 0.691) / 10.0);
        let relSum = 0.0, relCount = 0;
        for (let i = 0; i < blockZ.length; i++) {
          if (blockZ[i] > relThresh) { relSum += blockZ[i]; relCount++; }
        }
        if (relCount === 0) return -Infinity;
        return -0.691 + 10.0 * Math.log10(relSum / relCount);
      }
    }
  `;

  // --- Engine 1: Laroche-Dolson Identity Phase-Locked Spectral Engine ---
  const PHASE_LOCKED_CORE_SRC = `
    class PhaseLockedStretchCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        this.N = 2048;
        this.halfN = 1024;
        this.Hs = 256; // 8x overlap -> sum(hann^2) === 3.0 identically

        this.win = new Float32Array(this.N);
        for (let i = 0; i < this.N; i++) {
          this.win[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / this.N));
        }

        this.bitRev = new Uint16Array(this.N);
        const bits = 11;
        for (let i = 0; i < this.N; i++) {
          let x = i, r = 0;
          for (let b = 0; b < bits; b++) {
            r = (r << 1) | (x & 1);
            x >>= 1;
          }
          this.bitRev[i] = r;
        }
        this.cosTab = new Float32Array(this.halfN);
        this.sinTab = new Float32Array(this.halfN);
        for (let i = 0; i < this.halfN; i++) {
          const a = (-2.0 * Math.PI * i) / this.N;
          this.cosTab[i] = Math.cos(a);
          this.sinTab[i] = Math.sin(a);
        }

        this.Lr = new Float32Array(this.N);
        this.Li = new Float32Array(this.N);
        this.Rr = new Float32Array(this.N);
        this.Ri = new Float32Array(this.N);

        const bins = this.halfN + 1;
        this.magM = new Float32Array(bins);
        this.prevMagM = new Float32Array(bins);
        this.angM = new Float32Array(bins);
        this.prevAngM = new Float32Array(bins);
        this.synthAngM = new Float32Array(bins);
        this.rot = new Float32Array(bins);
        this.env = new Float32Array(bins);
        this.peaks = new Int32Array(bins);

        this.ringSize = 16384;
        this.ringMask = this.ringSize - 1;
        this.ringL = new Float32Array(this.ringSize);
        this.ringR = new Float32Array(this.ringSize);
        this.olaWrite = 0;
        this.ringRead = 0.0;
        this.ringAvail = 0;

        this.srcL = null;
        this.srcR = null;
        this.srcLen = 0;
        this.beatL = null;
        this.beatR = null;
        this.vocalL = null;
        this.vocalR = null;
        this.hasStems = false;
        this.hasAllStems = false;
        this.stemBlockReady = null;
        this.stemEdgeSamples = Math.max(64, Math.round(0.010 * this.sr));
        this.stemBlend = 0.0;
        this.targetBeatGain = 1.0;
        this.targetVocalGain = 1.0;
        this.beatGainSmooth = 1.0;
        this.vocalGainSmooth = 1.0;
        this.gainCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
        this.readPos = 0.0;

        this.playing = false;
        this.loop = true;
        this.speed = 1.0;
        this.pitchOn = false;
        this.pitchSemitones = 0.0;

        this.avgFlux = 0.0;
        this.transientCooldown = 0;
        this.firstFrame = true;

        this.fadeGain = 0.0;
        this.fadeStep = 1.0 / Math.max(1, Math.round(0.005 * this.sr));
        this.stopping = false;
      }

      loadBuffers(left, right) {
        this.srcL = left;
        this.srcR = right || left;
        this.srcLen = left ? left.length : 0;
        this.beatL = null;
        this.beatR = null;
        this.vocalL = null;
        this.vocalR = null;
        this.hasStems = false;
        this.hasAllStems = false;
        this.stemBlockReady = null;
        this.stemBlend = 0.0;
        this.seek(0);
      }

      loadStems(beatL, beatR, vocalL, vocalR, immediate = false) {
        if (!beatL || !vocalL || beatL.length !== this.srcLen || vocalL.length !== this.srcLen) return;
        this.beatL = beatL;
        this.beatR = beatR || beatL;
        this.vocalL = vocalL;
        this.vocalR = vocalR || vocalL;
        this.hasStems = true;
        this.hasAllStems = true;
        this.stemBlockReady = null;
        this.stemBlend = immediate ? 1.0 : 0.0;
      }

      patchStems(origStart, beatSliceL, beatSliceR, vocalSliceL, vocalSliceR) {
        if (!this.srcLen || !beatSliceL || !vocalSliceL) return;
        if (!this.beatL || this.beatL.length !== this.srcLen) {
          this.beatL = new Float32Array(this.srcLen);
          this.beatR = new Float32Array(this.srcLen);
          this.vocalL = new Float32Array(this.srcLen);
          this.vocalR = new Float32Array(this.srcLen);
          this.stemBlockReady = new Uint8Array(Math.ceil(this.srcLen / 1024));
          this.hasAllStems = false;
          this.stemBlend = 0.0;
        }
        const s = Math.max(0, origStart | 0);
        const count = Math.min(beatSliceL.length, this.srcLen - s);
        if (count <= 0) return;
        this.beatL.set(beatSliceL.subarray(0, count), s);
        this.beatR.set((beatSliceR || beatSliceL).subarray(0, count), s);
        this.vocalL.set(vocalSliceL.subarray(0, count), s);
        this.vocalR.set((vocalSliceR || vocalSliceL).subarray(0, count), s);

        if (this.stemBlockReady) {
          const bStart = s === 0 ? 0 : Math.ceil(s / 1024);
          const endIdx = s + count;
          const bEnd = endIdx >= this.srcLen
            ? this.stemBlockReady.length
            : Math.min(this.stemBlockReady.length, Math.floor(endIdx / 1024));
          for (let b = bStart; b < bEnd; b++) {
            this.stemBlockReady[b] = 1;
          }
        }
        this.hasStems = true;
      }

      markAllStemsReady() {
        if (!this.beatL || !this.vocalL) return;
        this.hasStems = true;
        this.hasAllStems = true;
        this.stemBlockReady = null;
      }

      stemSampleWeight(idx) {
        if (!this.hasStems || this.stemBlend <= 0.0001) return 0.0;
        if (this.hasAllStems || !this.stemBlockReady) return this.stemBlend;
        const b = idx >> 10;
        const ready = this.stemBlockReady;
        if (!ready[b]) return 0.0;
        const prevOk = b === 0 || ready[b - 1] === 1;
        const nextOk = (b + 1 >= ready.length) || ready[b + 1] === 1;
        if (prevOk && nextOk) return this.stemBlend;
        const local = idx & 1023;
        const edge = this.stemEdgeSamples;
        let fade = 1.0;
        if (!prevOk && local < edge) fade = Math.min(fade, local / edge);
        if (!nextOk && (1023 - local) < edge) fade = Math.min(fade, (1023 - local) / edge);
        return this.stemBlend * (fade < 0.0 ? 0.0 : fade);
      }

      sampleMixL(idx) {
        const orig = this.srcL[idx];
        const w = this.stemSampleWeight(idx);
        if (w <= 0.0001) return orig;
        const mixed = this.beatL[idx] * this.beatGainSmooth + this.vocalL[idx] * this.vocalGainSmooth;
        return w >= 0.9999 ? mixed : orig + (mixed - orig) * w;
      }

      sampleMixR(idx) {
        const orig = this.srcR[idx];
        const w = this.stemSampleWeight(idx);
        if (w <= 0.0001) return orig;
        const mixed = this.beatR[idx] * this.beatGainSmooth + this.vocalR[idx] * this.vocalGainSmooth;
        return w >= 0.9999 ? mixed : orig + (mixed - orig) * w;
      }

      catmullRomMix(isRight, pos, len) {
        const i1 = Math.floor(pos);
        const t = pos - i1;
        const i0 = Math.max(0, i1 - 1);
        const i2 = Math.min(len - 1, i1 + 1);
        const i3 = Math.min(len - 1, i1 + 2);
        const y0 = isRight ? this.sampleMixR(i0) : this.sampleMixL(i0);
        const y1 = isRight ? this.sampleMixR(i1) : this.sampleMixL(i1);
        const y2 = isRight ? this.sampleMixR(i2) : this.sampleMixL(i2);
        const y3 = isRight ? this.sampleMixR(i3) : this.sampleMixL(i3);
        const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        const a2 = -0.5 * y0 + 0.5 * y2;
        return ((a0 * t + a1) * t + a2) * t + y1;
      }

      seek(samplePos) {
        this.readPos = Math.max(0, Math.min(Math.max(0, this.srcLen - 1), samplePos));
        this.resetPV();
        this.fadeGain = 0.0;
      }

      resetPV() {
        this.ringL.fill(0);
        this.ringR.fill(0);
        this.olaWrite = 0;
        this.ringRead = 0.0;
        this.ringAvail = 0;
        this.prevMagM.fill(0);
        this.prevAngM.fill(0);
        this.synthAngM.fill(0);
        this.avgFlux = 0.0;
        this.transientCooldown = 0;
        this.firstFrame = true;
      }

      fft(re, im, inverse) {
        const N = this.N;
        const bitRev = this.bitRev;
        for (let i = 0; i < N; i++) {
          const j = bitRev[i];
          if (j > i) {
            let tr = re[i]; re[i] = re[j]; re[j] = tr;
            let ti = im[i]; im[i] = im[j]; im[j] = ti;
          }
        }
        const cosTab = this.cosTab;
        const sinTab = this.sinTab;
        for (let len = 2; len <= N; len <<= 1) {
          const half = len >> 1;
          const step = N / len;
          for (let i = 0; i < N; i += len) {
            for (let j = 0; j < half; j++) {
              const idx = j * step;
              const wr = cosTab[idx];
              const wi = inverse ? -sinTab[idx] : sinTab[idx];
              const u = i + j;
              const v = u + half;
              const vr = re[v] * wr - im[v] * wi;
              const vi = re[v] * wi + im[v] * wr;
              re[v] = re[u] - vr;
              im[v] = im[u] - vi;
              re[u] += vr;
              im[u] += vi;
            }
          }
        }
        if (inverse) {
          const invN = 1.0 / N;
          for (let i = 0; i < N; i++) {
            re[i] *= invN;
            im[i] *= invN;
          }
        }
      }

      catmullRom(buf, pos, len) {
        const i1 = Math.floor(pos);
        const t = pos - i1;
        const i0 = i1 > 0 ? i1 - 1 : 0;
        const i2 = i1 + 1 < len ? i1 + 1 : len - 1;
        const i3 = i1 + 2 < len ? i1 + 2 : len - 1;
        const y0 = buf[i0], y1 = buf[i1], y2 = buf[i2], y3 = buf[i3];
        const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        const a2 = -0.5 * y0 + 0.5 * y2;
        return ((a0 * t + a1) * t + a2) * t + y1;
      }

      catmullRomRing(ring, pos) {
        const mask = this.ringMask;
        const i1 = Math.floor(pos);
        const t = pos - i1;
        const y0 = ring[(i1 - 1) & mask];
        const y1 = ring[i1 & mask];
        const y2 = ring[(i1 + 1) & mask];
        const y3 = ring[(i1 + 2) & mask];
        const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        const a2 = -0.5 * y0 + 0.5 * y2;
        return ((a0 * t + a1) * t + a2) * t + y1;
      }

      processSpectralFrame(Ha, P) {
        const N = this.N;
        const halfN = this.halfN;
        const Hs = this.Hs;
        const srcL = this.srcL;
        const srcR = this.srcR;
        const srcLen = this.srcLen;
        const win = this.win;
        const Lr = this.Lr, Li = this.Li, Rr = this.Rr, Ri = this.Ri;

        const base = this.readPos;
        for (let i = 0; i < N; i++) {
          const p = base + i;
          if (p >= 0 && p < srcLen - 1) {
            const idx = Math.floor(p);
            const f = p - idx;
            const w = win[i];
            const sL0 = this.sampleMixL(idx);
            const sL1 = this.sampleMixL(idx + 1);
            const sR0 = this.sampleMixR(idx);
            const sR1 = this.sampleMixR(idx + 1);
            Lr[i] = (sL0 + f * (sL1 - sL0)) * w;
            Rr[i] = (sR0 + f * (sR1 - sR0)) * w;
          } else {
            Lr[i] = 0;
            Rr[i] = 0;
          }
          Li[i] = 0;
          Ri[i] = 0;
        }

        this.readPos += Ha;
        if (this.readPos >= srcLen) {
          if (this.loop) {
            this.readPos = this.readPos % Math.max(1, srcLen);
          } else {
            this.readPos = srcLen;
          }
        }

        this.fft(Lr, Li, false);
        this.fft(Rr, Ri, false);

        const magM = this.magM;
        const prevMagM = this.prevMagM;
        const angM = this.angM;
        const prevAngM = this.prevAngM;
        const synthAngM = this.synthAngM;
        const rot = this.rot;

        let flux = 0.0;
        for (let k = 0; k <= halfN; k++) {
          const mr = 0.5 * (Lr[k] + Rr[k]);
          const mi = 0.5 * (Li[k] + Ri[k]);
          const mag = Math.hypot(mr, mi);
          magM[k] = mag;
          angM[k] = Math.atan2(mi, mr);
          if (k >= 16) {
            const diff = mag - prevMagM[k];
            if (diff > 0) flux += diff;
          }
          prevMagM[k] = mag;
        }

        if (this.transientCooldown > 0) this.transientCooldown--;
        const isTransient = !this.firstFrame && this.transientCooldown === 0 && flux > 2.4 * this.avgFlux && flux > 8.0;
        this.avgFlux = this.avgFlux * 0.85 + flux * 0.15;

        if (this.firstFrame || isTransient) {
          for (let k = 0; k <= halfN; k++) {
            synthAngM[k] = angM[k];
            rot[k] = 0.0;
            prevAngM[k] = angM[k];
          }
          if (isTransient) this.transientCooldown = 4;
          this.firstFrame = false;
        } else {
          let numPeaks = 0;
          const peaks = this.peaks;
          for (let k = 2; k <= halfN - 2; k++) {
            const m = magM[k];
            if (m > magM[k - 1] && m > magM[k + 1] && m >= magM[k - 2] && m >= magM[k + 2]) {
              peaks[numPeaks++] = k;
            }
          }

          const twoPiOverN = (2.0 * Math.PI) / N;
          if (numPeaks === 0) {
            for (let k = 0; k <= halfN; k++) {
              const expected = twoPiOverN * k * Ha;
              let dPhi = angM[k] - prevAngM[k] - expected;
              dPhi -= 2.0 * Math.PI * Math.round(dPhi / (2.0 * Math.PI));
              const omega = twoPiOverN * k + dPhi / Math.max(1e-6, Ha);
              synthAngM[k] += omega * Hs;
              rot[k] = synthAngM[k] - angM[k];
              prevAngM[k] = angM[k];
            }
          } else {
            for (let pIdx = 0; pIdx < numPeaks; pIdx++) {
              const p = peaks[pIdx];
              const expected = twoPiOverN * p * Ha;
              let dPhi = angM[p] - prevAngM[p] - expected;
              dPhi -= 2.0 * Math.PI * Math.round(dPhi / (2.0 * Math.PI));
              const omega = twoPiOverN * p + dPhi / Math.max(1e-6, Ha);
              synthAngM[p] += omega * Hs;
              const peakRot = synthAngM[p] - angM[p];

              const startBin = pIdx === 0 ? 0 : ((peaks[pIdx - 1] + p) >> 1) + 1;
              const endBin = pIdx === numPeaks - 1 ? halfN : ((p + peaks[pIdx + 1]) >> 1);
              for (let k = startBin; k <= endBin; k++) {
                rot[k] = peakRot;
                synthAngM[k] = angM[k] + peakRot;
                prevAngM[k] = angM[k];
              }
            }
          }
        }

        const doFormant = Math.abs(P - 1.0) > 0.005;
        const env = this.env;
        if (doFormant) {
          const winHalf = 8;
          let acc = 0;
          for (let k = 0; k <= winHalf && k <= halfN; k++) acc += magM[k];
          for (let k = 0; k <= halfN; k++) {
            const addIdx = k + winHalf;
            const subIdx = k - winHalf - 1;
            if (addIdx <= halfN && k > 0) acc += magM[addIdx];
            if (subIdx >= 0) acc -= magM[subIdx];
            const count = Math.min(halfN, k + winHalf) - Math.max(0, k - winHalf) + 1;
            env[k] = acc / count;
          }
        }

        for (let k = 0; k <= halfN; k++) {
          const c = Math.cos(rot[k]);
          const s = Math.sin(rot[k]);
          let scale = 1.0;
          if (doFormant && k > 2) {
            const targetK = Math.min(halfN, Math.max(0, Math.round(k * P)));
            let r = env[targetK] / (env[k] + 1e-6);
            if (r < 0.4) r = 0.4;
            else if (r > 2.5) r = 2.5;
            scale = 0.3 + 0.7 * r;
          }

          const lr = (Lr[k] * c - Li[k] * s) * scale;
          const li = (Lr[k] * s + Li[k] * c) * scale;
          const rr = (Rr[k] * c - Ri[k] * s) * scale;
          const ri = (Rr[k] * s + Ri[k] * c) * scale;

          Lr[k] = lr; Li[k] = li;
          Rr[k] = rr; Ri[k] = ri;

          if (k > 0 && k < halfN) {
            const mk = N - k;
            Lr[mk] = lr; Li[mk] = -li;
            Rr[mk] = rr; Ri[mk] = -ri;
          }
        }

        this.fft(Lr, Li, true);
        this.fft(Rr, Ri, true);

        const invNorm = 1.0 / 3.0;
        const ringL = this.ringL;
        const ringR = this.ringR;
        const mask = this.ringMask;
        const wBase = this.olaWrite;
        for (let i = 0; i < N; i++) {
          const idx = (wBase + i) & mask;
          const w = win[i] * invNorm;
          ringL[idx] += Lr[i] * w;
          ringR[idx] += Rr[i] * w;
        }
        const clearStart = (wBase + N) & mask;
        for (let i = 0; i < Hs; i++) {
          const idx = (clearStart + i) & mask;
          ringL[idx] = 0;
          ringR[idx] = 0;
        }
        this.olaWrite = (wBase + Hs) & mask;
        this.ringAvail += Hs;
      }

      renderBlock(outL, outR) {
        const blockLen = outL.length;
        if (!this.srcL || this.srcLen === 0 || (!this.playing && this.fadeGain <= 0.0001)) {
          outL.fill(0);
          outR.fill(0);
          return false;
        }

        const S = this.speed;
        const P = this.pitchOn ? Math.pow(2.0, this.pitchSemitones / 12.0) : 1.0;
        const isBypass = Math.abs(S - 1.0) < 0.001 && Math.abs(P - 1.0) < 0.001;
        const isPureResample = !isBypass && this.pitchOn && Math.abs(S - P) < 0.002;
        const srcL = this.srcL;
        const srcR = this.srcR;
        const srcLen = this.srcLen;

        let ended = false;

        for (let i = 0; i < blockLen; i++) {
          if (this.hasStems && this.stemBlend < 1.0) {
            this.stemBlend = Math.min(1.0, this.stemBlend + this.gainCoef * 2.0);
          }
          this.beatGainSmooth += this.gainCoef * (this.targetBeatGain - this.beatGainSmooth);
          this.vocalGainSmooth += this.gainCoef * (this.targetVocalGain - this.vocalGainSmooth);

          if (this.playing && !this.stopping) {
            if (this.fadeGain < 1.0) {
              this.fadeGain = Math.min(1.0, this.fadeGain + this.fadeStep);
            }
          } else {
            if (this.fadeGain > 0.0) {
              this.fadeGain = Math.max(0.0, this.fadeGain - this.fadeStep);
            }
            if (this.fadeGain <= 0.0001) {
              this.playing = false;
              this.stopping = false;
              outL[i] = 0;
              outR[i] = 0;
              continue;
            }
          }

          let sL = 0, sR = 0;

          if (isBypass) {
            const idx = Math.floor(this.readPos);
            if (idx < srcLen) {
              sL = this.sampleMixL(idx);
              sR = this.sampleMixR(idx);
              this.readPos += 1.0;
            } else if (this.loop) {
              this.readPos = 0;
              sL = this.sampleMixL(0);
              sR = this.sampleMixR(0);
            } else {
              ended = true;
              this.playing = false;
            }
          } else if (isPureResample) {
            if (this.readPos < srcLen - 1) {
              sL = this.catmullRomMix(false, this.readPos, srcLen);
              sR = this.catmullRomMix(true, this.readPos, srcLen);
              this.readPos += S;
            } else if (this.loop) {
              this.readPos = this.readPos % Math.max(1, srcLen);
            } else {
              ended = true;
              this.playing = false;
            }
          } else {
            const Ha = this.Hs * (S / P);
            while (this.ringAvail < this.N + 16) {
              if (this.readPos >= srcLen && !this.loop) {
                ended = true;
                break;
              }
              this.processSpectralFrame(Ha, P);
            }
            if (Math.abs(P - 1.0) < 0.001) {
              const idx = Math.floor(this.ringRead) & this.ringMask;
              sL = this.ringL[idx];
              sR = this.ringR[idx];
              this.ringRead += 1.0;
              this.ringAvail -= 1.0;
            } else {
              sL = this.catmullRomRing(this.ringL, this.ringRead);
              sR = this.catmullRomRing(this.ringR, this.ringRead);
              this.ringRead += P;
              this.ringAvail -= P;
            }
            if (ended && this.ringAvail <= 0) {
              this.playing = false;
            }
          }

          outL[i] = sL * this.fadeGain;
          outR[i] = sR * this.fadeGain;
        }

        return ended;
      }
    }
  `;

  // --- Engine 2: Studio-Grade Upload-Time Neural Vocal/Beat Separation Worker (UVR MDX-Net ONNX) ---
  // Runs in a dedicated Web Worker using onnxruntime-web (WebGPU with automatic WASM fallback),
  // 44.1 kHz windowed-sinc resampling, N=7680 15x512 mixed-radix STFT/iSTFT, 50% Hann OLA chunking,
  // browser Cache API / IndexedDB persistence, and exact residual derivation (Beat = Original - Vocal).
  const STEM_WORKER_SRC = `
    'use strict';

    const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const MODEL_CANDIDATES = [
      {
        name: 'UVR-MDX-NET-Voc_FT',
        url: 'https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/UVR-MDX-NET-Voc_FT.onnx',
        compensate: 1.021
      },
      {
        name: 'Kim_Vocal_2',
        url: 'https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx',
        compensate: 1.009
      }
    ];

    const TARGET_SR = 44100;
    const N_FFT = 7680;
    const HOP = 1024;
    const DIM_F = 3072;
    const DIM_T = 256;
    const TRIM = N_FFT >> 1; // 3840
    const CHUNK_SAMPLES = HOP * (DIM_T - 1); // 261120
    const PAD_LEN = CHUNK_SAMPLES + 2 * TRIM; // 268800
    const CACHE_NAME = 'infinite-audio-labs-models-v1';
    const OVERLAP_RATIO = 0.10;
    const CHUNK_SPEC_LEN = 4 * DIM_F * DIM_T;

    let ort = null;
    let cachedSession = null;
    let cachedModelMeta = null;
    let sessionInitPromise = null;
    let activeProvider = 'CPU 1-Thread';
    let activeEngine = 'WASM';
    let activeThreads = 1;
    let activeInferencePromise = null;
    let gpuLimitsInfo = { maxBufferSize: 0, maxStorageBufferBindingSize: 0, maxComputeWorkgroupStorageSize: 0, hasF16: false, vendor: '', arch: '', isIntegratedIntel: false };
    let runtimeInfo = { crossOriginIsolated: false, isMobile: false, os: 'Unknown', platformLabel: 'Desktop', deviceMemory: 8, cores: 2 };

    // Fast Good-Thomas 3x5 PFA + 512-pt Radix-2 FFT7680 (7680 = 15 * 512)
    class FFT7680 {
      constructor() {
        this.bitRev = new Uint16Array(512);
        for (let i = 0; i < 512; i++) {
          let x = i, r = 0;
          for (let b = 0; b < 9; b++) { r = (r << 1) | (x & 1); x >>= 1; }
          this.bitRev[i] = r;
        }
        this.cos512 = new Float64Array(256);
        this.sin512 = new Float64Array(256);
        for (let i = 0; i < 256; i++) {
          const a = (-2 * Math.PI * i) / 512;
          this.cos512[i] = Math.cos(a);
          this.sin512[i] = Math.sin(a);
        }
        this.twRe = new Float64Array(15 * 512);
        this.twIm = new Float64Array(15 * 512);
        for (let k1 = 0; k1 < 15; k1++) {
          for (let n2 = 0; n2 < 512; n2++) {
            const a = (-2 * Math.PI * k1 * n2) / 7680;
            this.twRe[k1 * 512 + n2] = Math.cos(a);
            this.twIm[k1 * 512 + n2] = Math.sin(a);
          }
        }
        this.subRe = new Float64Array(15 * 512);
        this.subIm = new Float64Array(15 * 512);
      }

      fft512Offset(re, im, off, sign) {
        const bitRev = this.bitRev;
        for (let i = 0; i < 512; i++) {
          const j = bitRev[i];
          if (j > i) {
            const oi = off + i, oj = off + j;
            const tr = re[oi]; re[oi] = re[oj]; re[oj] = tr;
            const ti = im[oi]; im[oi] = im[oj]; im[oj] = ti;
          }
        }
        const cos = this.cos512, sin = this.sin512;
        for (let size = 2; size <= 512; size <<= 1) {
          const half = size >> 1;
          const step = 512 / size;
          for (let start = 0; start < 512; start += size) {
            const base = off + start;
            for (let k = 0; k < half; k++) {
              const wr = cos[k * step];
              const wi = sign * sin[k * step];
              const i0 = base + k, i1 = i0 + half;
              const tr = re[i1] * wr - im[i1] * wi;
              const ti = re[i1] * wi + im[i1] * wr;
              re[i1] = re[i0] - tr;
              im[i1] = im[i0] - ti;
              re[i0] += tr;
              im[i0] += ti;
            }
          }
        }
      }

      transform(re, im, inverse) {
        const sign = inverse ? -1 : 1;
        const subRe = this.subRe, subIm = this.subIm;
        const twRe = this.twRe, twIm = this.twIm;
        const S3 = -sign * 0.86602540378443864676;
        const s5_1 = -sign * 0.95105651629515357212;
        const s5_2 = -sign * 0.58778525229247312917;
        const c1 = 0.30901699437494742410;
        const c2 = -0.80901699437494742410;

        for (let n2 = 0; n2 < 512; n2++) {
          let a0r, a0i, a1r, a1i, a2r, a2i, tr, ti, ur, ui;
          a0r = re[n2]; a0i = im[n2]; a1r = re[2560 + n2]; a1i = im[2560 + n2]; a2r = re[5120 + n2]; a2i = im[5120 + n2];
          tr = a1r + a2r; ti = a1i + a2i;
          const g00r = a0r + tr, g00i = a0i + ti;
          ur = a0r - 0.5 * tr; ui = a0i - 0.5 * ti;
          const d0r = (a1r - a2r) * S3, d0i = (a1i - a2i) * S3;
          const g10r = ur - d0i, g10i = ui + d0r;
          const g20r = ur + d0i, g20i = ui - d0r;

          a0r = re[1536 + n2]; a0i = im[1536 + n2]; a1r = re[4096 + n2]; a1i = im[4096 + n2]; a2r = re[6656 + n2]; a2i = im[6656 + n2];
          tr = a1r + a2r; ti = a1i + a2i;
          const g01r = a0r + tr, g01i = a0i + ti;
          ur = a0r - 0.5 * tr; ui = a0i - 0.5 * ti;
          const d1r = (a1r - a2r) * S3, d1i = (a1i - a2i) * S3;
          const g11r = ur - d1i, g11i = ui + d1r;
          const g21r = ur + d1i, g21i = ui - d1r;

          a0r = re[3072 + n2]; a0i = im[3072 + n2]; a1r = re[5632 + n2]; a1i = im[5632 + n2]; a2r = re[512 + n2]; a2i = im[512 + n2];
          tr = a1r + a2r; ti = a1i + a2i;
          const g02r = a0r + tr, g02i = a0i + ti;
          ur = a0r - 0.5 * tr; ui = a0i - 0.5 * ti;
          const d2r = (a1r - a2r) * S3, d2i = (a1i - a2i) * S3;
          const g12r = ur - d2i, g12i = ui + d2r;
          const g22r = ur + d2i, g22i = ui - d2r;

          a0r = re[4608 + n2]; a0i = im[4608 + n2]; a1r = re[7168 + n2]; a1i = im[7168 + n2]; a2r = re[2048 + n2]; a2i = im[2048 + n2];
          tr = a1r + a2r; ti = a1i + a2i;
          const g03r = a0r + tr, g03i = a0i + ti;
          ur = a0r - 0.5 * tr; ui = a0i - 0.5 * ti;
          const d3r = (a1r - a2r) * S3, d3i = (a1i - a2i) * S3;
          const g13r = ur - d3i, g13i = ui + d3r;
          const g23r = ur + d3i, g23i = ui - d3r;

          a0r = re[6144 + n2]; a0i = im[6144 + n2]; a1r = re[1024 + n2]; a1i = im[1024 + n2]; a2r = re[3584 + n2]; a2i = im[3584 + n2];
          tr = a1r + a2r; ti = a1i + a2i;
          const g04r = a0r + tr, g04i = a0i + ti;
          ur = a0r - 0.5 * tr; ui = a0i - 0.5 * ti;
          const d4r = (a1r - a2r) * S3, d4i = (a1i - a2i) * S3;
          const g14r = ur - d4i, g14i = ui + d4r;
          const g24r = ur + d4i, g24i = ui - d4r;

          let t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, m1r, m1i, m2r, m2i, o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i, o4r, o4i, idx;

          t1r = g01r + g04r; t1i = g01i + g04i; t2r = g02r + g03r; t2i = g02i + g03i;
          t3r = g01r - g04r; t3i = g01i - g04i; t4r = g02r - g03r; t4i = g02i - g03i;
          o0r = g00r + t1r + t2r; o0i = g00i + t1i + t2i;
          m1r = g00r + c1 * t1r + c2 * t2r; m1i = g00i + c1 * t1i + c2 * t2i;
          m2r = g00r + c2 * t1r + c1 * t2r; m2i = g00i + c2 * t1i + c1 * t2i;
          tr = s5_1 * t3r + s5_2 * t4r; ti = s5_1 * t3i + s5_2 * t4i;
          o1r = m1r - ti; o1i = m1i + tr; o4r = m1r + ti; o4i = m1i - tr;
          tr = s5_2 * t3r - s5_1 * t4r; ti = s5_2 * t3i - s5_1 * t4i;
          o2r = m2r - ti; o2i = m2i + tr; o3r = m2r + ti; o3i = m2i - tr;
          subRe[n2] = o0r; subIm[n2] = o0i;
          idx = 3072 + n2; subRe[idx] = o1r * twRe[idx] - o1i * (sign * twIm[idx]); subIm[idx] = o1r * (sign * twIm[idx]) + o1i * twRe[idx];
          idx = 6144 + n2; subRe[idx] = o2r * twRe[idx] - o2i * (sign * twIm[idx]); subIm[idx] = o2r * (sign * twIm[idx]) + o2i * twRe[idx];
          idx = 1536 + n2; subRe[idx] = o3r * twRe[idx] - o3i * (sign * twIm[idx]); subIm[idx] = o3r * (sign * twIm[idx]) + o3i * twRe[idx];
          idx = 4608 + n2; subRe[idx] = o4r * twRe[idx] - o4i * (sign * twIm[idx]); subIm[idx] = o4r * (sign * twIm[idx]) + o4i * twRe[idx];

          t1r = g11r + g14r; t1i = g11i + g14i; t2r = g12r + g13r; t2i = g12i + g13i;
          t3r = g11r - g14r; t3i = g11i - g14i; t4r = g12r - g13r; t4i = g12i - g13i;
          o0r = g10r + t1r + t2r; o0i = g10i + t1i + t2i;
          m1r = g10r + c1 * t1r + c2 * t2r; m1i = g10i + c1 * t1i + c2 * t2i;
          m2r = g10r + c2 * t1r + c1 * t2r; m2i = g10i + c2 * t1i + c1 * t2i;
          tr = s5_1 * t3r + s5_2 * t4r; ti = s5_1 * t3i + s5_2 * t4i;
          o1r = m1r - ti; o1i = m1i + tr; o4r = m1r + ti; o4i = m1i - tr;
          tr = s5_2 * t3r - s5_1 * t4r; ti = s5_2 * t3i - s5_1 * t4i;
          o2r = m2r - ti; o2i = m2i + tr; o3r = m2r + ti; o3i = m2i - tr;
          idx = 5120 + n2; subRe[idx] = o0r * twRe[idx] - o0i * (sign * twIm[idx]); subIm[idx] = o0r * (sign * twIm[idx]) + o0i * twRe[idx];
          idx = 512  + n2; subRe[idx] = o1r * twRe[idx] - o1i * (sign * twIm[idx]); subIm[idx] = o1r * (sign * twIm[idx]) + o1i * twRe[idx];
          idx = 3584 + n2; subRe[idx] = o2r * twRe[idx] - o2i * (sign * twIm[idx]); subIm[idx] = o2r * (sign * twIm[idx]) + o2i * twRe[idx];
          idx = 6656 + n2; subRe[idx] = o3r * twRe[idx] - o3i * (sign * twIm[idx]); subIm[idx] = o3r * (sign * twIm[idx]) + o3i * twRe[idx];
          idx = 2048 + n2; subRe[idx] = o4r * twRe[idx] - o4i * (sign * twIm[idx]); subIm[idx] = o4r * (sign * twIm[idx]) + o4i * twRe[idx];

          t1r = g21r + g24r; t1i = g21i + g24i; t2r = g22r + g23r; t2i = g22i + g23i;
          t3r = g21r - g24r; t3i = g21i - g24i; t4r = g22r - g23r; t4i = g22i - g23i;
          o0r = g20r + t1r + t2r; o0i = g20i + t1i + t2i;
          m1r = g20r + c1 * t1r + c2 * t2r; m1i = g20i + c1 * t1i + c2 * t2i;
          m2r = g20r + c2 * t1r + c1 * t2r; m2i = g20i + c2 * t1i + c1 * t2i;
          tr = s5_1 * t3r + s5_2 * t4r; ti = s5_1 * t3i + s5_2 * t4i;
          o1r = m1r - ti; o1i = m1i + tr; o4r = m1r + ti; o4i = m1i - tr;
          tr = s5_2 * t3r - s5_1 * t4r; ti = s5_2 * t3i - s5_1 * t4i;
          o2r = m2r - ti; o2i = m2i + tr; o3r = m2r + ti; o3i = m2i - tr;
          idx = 2560 + n2; subRe[idx] = o0r * twRe[idx] - o0i * (sign * twIm[idx]); subIm[idx] = o0r * (sign * twIm[idx]) + o0i * twRe[idx];
          idx = 5632 + n2; subRe[idx] = o1r * twRe[idx] - o1i * (sign * twIm[idx]); subIm[idx] = o1r * (sign * twIm[idx]) + o1i * twRe[idx];
          idx = 1024 + n2; subRe[idx] = o2r * twRe[idx] - o2i * (sign * twIm[idx]); subIm[idx] = o2r * (sign * twIm[idx]) + o2i * twRe[idx];
          idx = 4096 + n2; subRe[idx] = o3r * twRe[idx] - o3i * (sign * twIm[idx]); subIm[idx] = o3r * (sign * twIm[idx]) + o3i * twRe[idx];
          idx = 7168 + n2; subRe[idx] = o4r * twRe[idx] - o4i * (sign * twIm[idx]); subIm[idx] = o4r * (sign * twIm[idx]) + o4i * twRe[idx];
        }

        for (let k1 = 0; k1 < 15; k1++) {
          const off = k1 * 512;
          this.fft512Offset(subRe, subIm, off, sign);
          for (let k2 = 0; k2 < 512; k2++) {
            const outIdx = k2 * 15 + k1;
            re[outIdx] = subRe[off + k2];
            im[outIdx] = subIm[off + k2];
          }
        }

        if (inverse) {
          const inv = 1.0 / 7680.0;
          for (let i = 0; i < 7680; i++) {
            re[i] *= inv;
            im[i] *= inv;
          }
        }
      }
    }

    const fft = new FFT7680();
    const hannN = new Float64Array(N_FFT);
    for (let i = 0; i < N_FFT; i++) {
      hannN[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / N_FFT));
    }
    const chunkHann = new Float32Array(CHUNK_SAMPLES);
    for (let i = 0; i < CHUNK_SAMPLES; i++) {
      chunkHann[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / CHUNK_SAMPLES));
    }

    // Cached 1024-phase x 12-tap Blackman-windowed Sinc resampler
    const RESAMP_PHASES = 1024;
    const RESAMP_TAPS = 12;
    const RESAMP_HALF = RESAMP_TAPS >> 1;
    const resampleTableCache = new Map();
    function buildResampleTable(cutoff) {
      const key = cutoff.toFixed(6);
      const cached = resampleTableCache.get(key);
      if (cached) return cached;
      const tab = new Float32Array(RESAMP_PHASES * RESAMP_TAPS);
      for (let p = 0; p < RESAMP_PHASES; p++) {
        const frac = p / RESAMP_PHASES;
        let wSum = 0.0;
        const base = p * RESAMP_TAPS;
        for (let t = 0; t < RESAMP_TAPS; t++) {
          const dx = frac - (t - RESAMP_HALF + 1);
          const xNorm = dx / RESAMP_HALF;
          let w = 0.0;
          if (Math.abs(xNorm) < 1.0) {
            const bWin = 0.42 + 0.50 * Math.cos(Math.PI * xNorm) + 0.08 * Math.cos(2.0 * Math.PI * xNorm);
            const ax = dx * cutoff;
            const sinc = Math.abs(ax) < 1e-6 ? 1.0 : Math.sin(Math.PI * ax) / (Math.PI * ax);
            w = sinc * bWin;
          }
          tab[base + t] = w;
          wSum += w;
        }
        const inv = wSum > 1e-8 ? (1.0 / wSum) : 1.0;
        for (let t = 0; t < RESAMP_TAPS; t++) tab[base + t] *= inv;
      }
      resampleTableCache.set(key, tab);
      return tab;
    }

    function resampleSinc(input, srcRate, dstRate, targetLen) {
      if (srcRate === dstRate && input.length === targetLen) {
        return new Float32Array(input);
      }
      const inLen = input.length;
      const out = new Float32Array(targetLen);
      const ratio = srcRate / dstRate;
      const cutoff = Math.min(1.0, dstRate / srcRate) * 0.96;
      const tab = buildResampleTable(cutoff);

      for (let i = 0; i < targetLen; i++) {
        const pos = i * ratio;
        const i0 = Math.floor(pos);
        const pIdx = Math.min(RESAMP_PHASES - 1, Math.floor((pos - i0) * RESAMP_PHASES));
        const tBase = pIdx * RESAMP_TAPS;
        const jStart = i0 - RESAMP_HALF + 1;
        let sum = 0.0;
        if (jStart >= 0 && jStart + RESAMP_TAPS <= inLen) {
          for (let t = 0; t < RESAMP_TAPS; t++) sum += input[jStart + t] * tab[tBase + t];
        } else {
          for (let t = 0; t < RESAMP_TAPS; t++) {
            const j = jStart + t;
            if (j >= 0 && j < inLen) sum += input[j] * tab[tBase + t];
          }
        }
        out[i] = sum;
      }
      return out;
    }

    function resampleSincSlice(accL, accR, div, trimOff, len44k, postScale, origStart, origEnd, srcRate, dstRate) {
      const outLen = Math.max(0, origEnd - origStart);
      const outL = new Float32Array(outLen);
      const outR = new Float32Array(outLen);
      if (outLen === 0) return { vocalL: outL, vocalR: outR };

      if (srcRate === dstRate && len44k >= origEnd) {
        for (let i = 0; i < outLen; i++) {
          const p = trimOff + origStart + i;
          const d = div[p];
          if (d > 1e-6) {
            const s = postScale / d;
            outL[i] = accL[p] * s;
            outR[i] = accR[p] * s;
          }
        }
        return { vocalL: outL, vocalR: outR };
      }

      const ratio = srcRate / dstRate;
      const cutoff = Math.min(1.0, dstRate / srcRate) * 0.96;
      const tab = buildResampleTable(cutoff);

      for (let i = 0; i < outLen; i++) {
        const pos = (origStart + i) * ratio;
        const i0 = Math.floor(pos);
        const pIdx = Math.min(RESAMP_PHASES - 1, Math.floor((pos - i0) * RESAMP_PHASES));
        const tBase = pIdx * RESAMP_TAPS;
        const jStart = i0 - RESAMP_HALF + 1;
        let sumL = 0.0;
        let sumR = 0.0;
        for (let t = 0; t < RESAMP_TAPS; t++) {
          const j = jStart + t;
          if (j >= 0 && j < len44k) {
            const p = trimOff + j;
            const d = div[p];
            if (d > 1e-6) {
              const coeff = (postScale / d) * tab[tBase + t];
              sumL += accL[p] * coeff;
              sumR += accR[p] * coeff;
            }
          }
        }
        outL[i] = sumL;
        outR[i] = sumR;
      }
      return { vocalL: outL, vocalR: outR };
    }

    function openIdb() {
      return new Promise((resolve, reject) => {
        if (typeof indexedDB === 'undefined') return reject(new Error('No IndexedDB'));
        const req = indexedDB.open('infinite-audio-labs-idb', 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains('models')) db.createObjectStore('models');
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
    }

    async function readCachedModel(url) {
      if (typeof caches !== 'undefined') {
        try {
          const cache = await caches.open(CACHE_NAME);
          const match = await cache.match(url);
          if (match) return await match.arrayBuffer();
        } catch (_) {}
      }
      try {
        const db = await openIdb();
        return await new Promise((resolve, reject) => {
          const tx = db.transaction('models', 'readonly');
          const req = tx.objectStore('models').get(url);
          req.onsuccess = () => resolve(req.result || null);
          req.onerror = () => reject(req.error);
        });
      } catch (_) {
        return null;
      }
    }

    async function writeCachedModel(url, buffer) {
      if (typeof caches !== 'undefined') {
        try {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(url, new Response(buffer, {
            headers: { 'Content-Type': 'application/octet-stream' }
          }));
          return;
        } catch (_) {}
      }
      try {
        const db = await openIdb();
        await new Promise((resolve, reject) => {
          const tx = db.transaction('models', 'readwrite');
          const req = tx.objectStore('models').put(buffer, url);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error);
        });
      } catch (_) {}
    }

    async function fetchModelWithProgress(candidate, jobId) {
      const cached = await readCachedModel(candidate.url);
      if (cached && cached.byteLength > 1000000) {
        self.postMessage({ type: 'progress', jobId, phase: 'model', pct: 100, detail: 'Loaded cached ' + candidate.name });
        return cached;
      }

      const res = await fetch(candidate.url, { mode: 'cors' });
      if (!res.ok) throw new Error('HTTP ' + res.status + ' fetching ' + candidate.name);

      const total = parseInt(res.headers.get('Content-Length') || '0', 10);
      let buf;
      if (res.body && res.body.getReader) {
        const reader = res.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const step = await reader.read();
          if (step.done) break;
          chunks.push(step.value);
          received += step.value.byteLength;
          const pct = total > 0 ? Math.min(99, Math.round((received / total) * 100)) : 50;
          const mb = (received / (1024 * 1024)).toFixed(1);
          const totMb = total > 0 ? (total / (1024 * 1024)).toFixed(1) : '?';
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'download',
            pct,
            detail: 'Downloading Vocal AI Model (' + mb + '/' + totMb + ' MB)'
          });
        }
        const merged = new Uint8Array(received);
        let offset = 0;
        for (let i = 0; i < chunks.length; i++) {
          merged.set(chunks[i], offset);
          offset += chunks[i].byteLength;
        }
        buf = merged.buffer;
      } else {
        buf = await res.arrayBuffer();
      }

      await writeCachedModel(candidate.url, buf);
      return buf;
    }

    function computeTargetThreads() {
      const isolated = Boolean((typeof self !== 'undefined' && self.crossOriginIsolated) || runtimeInfo.crossOriginIsolated);
      const cores = Math.max(1, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || runtimeInfo.cores || 2);
      if (!isolated) return 1;
      const devMem = runtimeInfo.deviceMemory || (typeof navigator !== 'undefined' && navigator.deviceMemory) || 8;
      const isMobile = Boolean(runtimeInfo.isMobile) || devMem <= 4;
      return isMobile
        ? Math.min(Math.max(2, Math.floor(cores * 0.75)), 4)
        : Math.min(Math.max(2, cores - 2), 6);
    }

    function cpuLabel(threads) {
      return threads > 1 ? ('CPU ' + threads + '-Thread WASM') : 'CPU 1-Thread WASM';
    }

    async function probeWebGPU() {
      if (typeof navigator === 'undefined' || !navigator.gpu) return null;
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) return null;
        const limits = adapter.limits || {};
        const maxBuf = limits.maxBufferSize || 0;
        const maxStorage = limits.maxStorageBufferBindingSize || 0;
        const maxWg = limits.maxComputeWorkgroupStorageSize || 0;
        if (maxBuf < 64 * 1024 * 1024 || maxStorage < 64 * 1024 * 1024) {
          console.warn('[NeuralStemWorker] WebGPU adapter limits too low:', maxBuf, maxStorage);
          return null;
        }
        const info = adapter.info || {};
        const vendor = String(info.vendor || '').toLowerCase();
        const arch = String(info.architecture || '').toLowerCase();
        const desc = String(info.description || '').toLowerCase();
        const isIntegratedIntel = vendor.includes('intel') || arch.includes('gen-') || desc.includes('intel');
        gpuLimitsInfo = {
          maxBufferSize: maxBuf,
          maxStorageBufferBindingSize: maxStorage,
          maxComputeWorkgroupStorageSize: maxWg,
          hasF16: Boolean(adapter.features && adapter.features.has('shader-f16')),
          vendor,
          arch,
          isIntegratedIntel
        };
        return adapter;
      } catch (_) {
        return null;
      }
    }

    function modelBatchLimit(session) {
      try {
        const metaMap = session.inputMetadata;
        const inName = session.inputNames && session.inputNames[0];
        let dims = null;
        if (Array.isArray(metaMap) && metaMap[0]) {
          dims = metaMap[0].dimensions || metaMap[0].shape || null;
        } else if (metaMap && inName && metaMap[inName]) {
          dims = metaMap[inName].dimensions || metaMap[inName].shape || null;
        }
        if (Array.isArray(dims) && dims.length > 0 && typeof dims[0] === 'number' && dims[0] > 0) {
          return dims[0];
        }
      } catch (_) {}
      return 4;
    }

    async function runSmokeCheck(session) {
      const inName = session.inputNames[0];
      const outName = session.outputNames[0];
      const zeros = new Float32Array(CHUNK_SPEC_LEN);
      const smokeIn = new ort.Tensor('float32', zeros, [1, 4, DIM_F, DIM_T]);
      let smokeOut = null;
      try {
        const res = await session.run({ [inName]: smokeIn });
        smokeOut = res && res[outName];
        const outData = smokeOut && (typeof smokeOut.getData === 'function' ? await smokeOut.getData() : smokeOut.data);
        if (!outData || outData.length !== CHUNK_SPEC_LEN) {
          throw new Error('Unexpected smoke output shape');
        }
      } finally {
        try { if (typeof smokeIn.dispose === 'function') smokeIn.dispose(); } catch (_) {}
        try { if (smokeOut && typeof smokeOut.dispose === 'function') smokeOut.dispose(); } catch (_) {}
      }
    }

    function createWasmOptions(threads) {
      return {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: true,
        executionMode: 'parallel',
        intraOpNumThreads: threads,
        interOpNumThreads: 1
      };
    }

    async function ensureSession(jobId, silent) {
      activeThreads = computeTargetThreads();
      if (cachedSession) {
        if (ort) ort.env.wasm.numThreads = activeThreads;
        return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };
      }
      if (sessionInitPromise) {
        return await sessionInitPromise;
      }

      sessionInitPromise = (async () => {
        if (!ort) {
          if (!silent) self.postMessage({ type: 'progress', jobId, phase: 'init', pct: 2, detail: 'Loading ONNX Runtime WebGPU...' });
          try {
            ort = await import(ORT_BASE + 'ort.webgpu.min.mjs');
          } catch (webgpuImportErr) {
            try {
              ort = await import(ORT_BASE + 'ort.all.min.mjs');
            } catch (ortErr) {
              throw new Error('ORT load failed: ' + (ortErr && ortErr.message ? ortErr.message : String(ortErr)));
            }
          }
          ort.env.wasm.wasmPaths = ORT_BASE;
          ort.env.wasm.proxy = false;
          ort.env.wasm.simd = true;
          ort.env.wasm.numThreads = activeThreads;
        } else {
          ort.env.wasm.numThreads = activeThreads;
        }

        if (cachedSession) return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };

        const gpuAdapter = await probeWebGPU();
        const gpuReady = Boolean(gpuAdapter);
        const plannedLabel = gpuReady ? 'WebGPU' : cpuLabel(activeThreads);

        let lastErr = null;
        for (let i = 0; i < MODEL_CANDIDATES.length; i++) {
          const candidate = MODEL_CANDIDATES[i];
          try {
            let modelBuf = await fetchModelWithProgress(candidate, silent ? -1 : jobId);
            if (!silent) {
              self.postMessage({
                type: 'progress',
                jobId,
                phase: 'init',
                pct: 5,
                detail: 'Initializing Neural Engine (' + plannedLabel + ')...'
              });
            }
            let bytes = new Uint8Array(modelBuf);
            modelBuf = null;

            if (gpuReady) {
              let gpuSession = null;
              try {
                gpuSession = await ort.InferenceSession.create(bytes, {
                  executionProviders: [{ name: 'webgpu', deviceType: 'gpu', powerPreference: 'high-performance', preferredLayout: 'NHWC' }],
                  graphOptimizationLevel: 'all',
                  enableCpuMemArena: true,
                  enableMemPattern: true,
                  executionMode: 'sequential'
                });
                if (silent) {
                  await runSmokeCheck(gpuSession);
                }
                bytes = null;
                cachedSession = gpuSession;
                activeEngine = 'WebGPU';
                activeProvider = 'WebGPU';
                cachedModelMeta = candidate;
                return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };
              } catch (gpuErr) {
                console.warn('[NeuralStemWorker] WebGPU session create failed, falling back to WASM:', gpuErr);
                try { if (gpuSession && typeof gpuSession.release === 'function') await gpuSession.release(); } catch (_) {}
              }
            }

            const wasmSession = await ort.InferenceSession.create(bytes, createWasmOptions(activeThreads));
            bytes = null;
            cachedSession = wasmSession;
            activeEngine = 'WASM';
            activeProvider = cpuLabel(activeThreads);
            cachedModelMeta = candidate;
            return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };
          } catch (err) {
            lastErr = err;
            console.warn('[NeuralStemWorker] Candidate failed:', candidate.name, err);
          }
        }
        throw lastErr || new Error('Failed to load neural vocal separation model');
      })();

      try {
        return await sessionInitPromise;
      } finally {
        sessionInitPromise = null;
      }
    }

    // Double-buffered zero-allocation Center=True STFT & iSTFT scratch storage
    const segL = new Float32Array(CHUNK_SAMPLES);
    const segR = new Float32Array(CHUNK_SAMPLES);
    const padL = new Float32Array(PAD_LEN);
    const padR = new Float32Array(PAD_LEN);
    const fftRe = new Float64Array(N_FFT);
    const fftIm = new Float64Array(N_FFT);
    const outPadL = new Float64Array(PAD_LEN);
    const outPadR = new Float64Array(PAD_LEN);
    const winNorm = new Float64Array(PAD_LEN);
    const stftBufs = [new Float32Array(CHUNK_SPEC_LEN), new Float32Array(CHUNK_SPEC_LEN)];

    function getStftBuf(slot, batchSize) {
      const needed = batchSize * CHUNK_SPEC_LEN;
      if (stftBufs[slot].length < needed) {
        stftBufs[slot] = new Float32Array(needed);
      }
      return stftBufs[slot];
    }

    function computeChunkSTFT(mixL, mixR, startOffset, dstBuf, dstOffset) {
      const len = mixL.length;
      const avail = Math.min(CHUNK_SAMPLES, Math.max(0, len - startOffset));
      if (avail > 0) {
        segL.set(mixL.subarray(startOffset, startOffset + avail), 0);
        segR.set(mixR.subarray(startOffset, startOffset + avail), 0);
      }
      if (avail < CHUNK_SAMPLES) {
        segL.fill(0, avail);
        segR.fill(0, avail);
      }

      padL.fill(0, 0, TRIM);
      padR.fill(0, 0, TRIM);
      padL.set(segL, TRIM);
      padR.set(segR, TRIM);
      for (let i = 0; i < TRIM; i++) {
        padL[TRIM - 1 - i] = segL[i + 1];
        padR[TRIM - 1 - i] = segR[i + 1];
        padL[TRIM + CHUNK_SAMPLES + i] = segL[CHUNK_SAMPLES - 2 - i];
        padR[TRIM + CHUNK_SAMPLES + i] = segR[CHUNK_SAMPLES - 2 - i];
      }

      const p0 = dstOffset;
      const p1 = dstOffset + DIM_F * DIM_T;
      const p2 = dstOffset + 2 * DIM_F * DIM_T;
      const p3 = dstOffset + 3 * DIM_F * DIM_T;
      for (let t = 0; t < DIM_T; t++) {
        const off = t * HOP;
        for (let i = 0; i < N_FFT; i++) {
          const w = hannN[i];
          fftRe[i] = padL[off + i] * w;
          fftIm[i] = padR[off + i] * w;
        }
        fft.transform(fftRe, fftIm, false);
        for (let k = 0; k < 3; k++) {
          const idx = k * DIM_T + t;
          dstBuf[p0 + idx] = 0;
          dstBuf[p1 + idx] = 0;
          dstBuf[p2 + idx] = 0;
          dstBuf[p3 + idx] = 0;
        }
        for (let k = 3; k < DIM_F; k++) {
          const mk = N_FFT - k;
          const zkr = fftRe[k], zki = fftIm[k];
          const zmr = fftRe[mk], zmi = fftIm[mk];
          const idx = k * DIM_T + t;
          dstBuf[p0 + idx] = 0.5 * (zkr + zmr);
          dstBuf[p1 + idx] = 0.5 * (zki - zmi);
          dstBuf[p2 + idx] = 0.5 * (zki + zmi);
          dstBuf[p3 + idx] = 0.5 * (zmr - zkr);
        }
      }
    }

    function computeChunkISTFT(specOut, specOffset, outChunkL, outChunkR) {
      outPadL.fill(0);
      outPadR.fill(0);
      winNorm.fill(0);

      const p0 = specOffset;
      const p1 = specOffset + DIM_F * DIM_T;
      const p2 = specOffset + 2 * DIM_F * DIM_T;
      const p3 = specOffset + 3 * DIM_F * DIM_T;
      for (let t = 0; t < DIM_T; t++) {
        fftRe.fill(0, DIM_F, N_FFT - DIM_F + 1);
        fftIm.fill(0, DIM_F, N_FFT - DIM_F + 1);
        const l0r = specOut[p0 + t], l0i = specOut[p1 + t];
        const r0r = specOut[p2 + t], r0i = specOut[p3 + t];
        fftRe[0] = l0r - r0i;
        fftIm[0] = l0i + r0r;
        for (let k = 1; k < DIM_F; k++) {
          const idx = k * DIM_T + t;
          const lkr = specOut[p0 + idx], lki = specOut[p1 + idx];
          const rkr = specOut[p2 + idx], rki = specOut[p3 + idx];
          fftRe[k] = lkr - rki;
          fftIm[k] = lki + rkr;
          const mk = N_FFT - k;
          fftRe[mk] = lkr + rki;
          fftIm[mk] = -lki + rkr;
        }
        fft.transform(fftRe, fftIm, true);
        const off = t * HOP;
        for (let i = 0; i < N_FFT; i++) {
          const w = hannN[i];
          outPadL[off + i] += fftRe[i] * w;
          outPadR[off + i] += fftIm[i] * w;
          winNorm[off + i] += w * w;
        }
      }

      for (let i = 0; i < CHUNK_SAMPLES; i++) {
        const n = winNorm[TRIM + i];
        outChunkL[i] = n > 1e-8 ? (outPadL[TRIM + i] / n) : 0.0;
        outChunkR[i] = n > 1e-8 ? (outPadR[TRIM + i] / n) : 0.0;
      }
    }

    async function hasAnyCachedModel() {
      for (let i = 0; i < MODEL_CANDIDATES.length; i++) {
        const url = MODEL_CANDIDATES[i].url;
        if (typeof caches !== 'undefined') {
          try {
            const cache = await caches.open(CACHE_NAME);
            if (await cache.match(url)) return true;
          } catch (_) {}
        }
        if (await getModelFromIdb(url)) return true;
      }
      return false;
    }

    let currentJobId = 0;
    let playheadOrigSample = 0;

    function pickNextChunkIndices(starts, doneMask, excludeMask, maxCount, target44kPos) {
      const n = starts.length;
      if (maxCount <= 0) return [];
      // Find first uncompleted chunk covering or ahead of target44kPos
      let anchor = -1;
      for (let i = 0; i < n; i++) {
        if (doneMask[i] || (excludeMask && excludeMask[i])) continue;
        const s = starts[i];
        if (s <= target44kPos && target44kPos < s + CHUNK_SAMPLES) {
          anchor = i;
          break;
        }
      }
      if (anchor < 0) {
        for (let i = 0; i < n; i++) {
          if (!doneMask[i] && !(excludeMask && excludeMask[i]) && starts[i] >= target44kPos) {
            anchor = i;
            break;
          }
        }
      }
      if (anchor < 0) {
        for (let i = 0; i < n; i++) {
          if (!doneMask[i] && !(excludeMask && excludeMask[i])) {
            anchor = i;
            break;
          }
        }
      }
      if (anchor < 0) return [];

      const picked = [anchor];
      for (let step = 1; picked.length < maxCount && step < n; step++) {
        const idx = (anchor + step) % n;
        if (!doneMask[idx] && !(excludeMask && excludeMask[idx])) {
          picked.push(idx);
        }
      }
      return picked;
    }

    self.onmessage = async (e) => {
      const msg = e.data;
      if (!msg) return;
      if (msg.runtimeInfo) {
        runtimeInfo = Object.assign(runtimeInfo, msg.runtimeInfo);
      }

      if (msg.type === 'prewarm') {
        try {
          if (!ort) {
            try { ort = await import(ORT_BASE + 'ort.webgpu.min.mjs'); } catch (_) { ort = await import(ORT_BASE + 'ort.all.min.mjs'); }
            ort.env.wasm.wasmPaths = ORT_BASE;
            ort.env.wasm.proxy = false;
            ort.env.wasm.simd = true;
            ort.env.wasm.numThreads = computeTargetThreads();
          }
          if (!cachedSession && (await hasAnyCachedModel())) {
            await ensureSession(0, true);
          }
        } catch (_) {}
        return;
      }

      if (msg.type === 'reprioritize') {
        if (msg.jobId === currentJobId && typeof msg.sample === 'number') {
          playheadOrigSample = Math.max(0, msg.sample);
        }
        return;
      }

      if (msg.type === 'abort') {
        if (!msg.jobId || msg.jobId === currentJobId) {
          currentJobId += 1;
        }
        return;
      }

      if (msg.type !== 'separate') return;
      const jobId = msg.jobId;
      currentJobId = jobId;
      playheadOrigSample = Math.max(0, msg.playheadSample || 0);
      if (activeInferencePromise) {
        try { await activeInferencePromise; } catch (_) {}
        if (jobId !== currentJobId) return;
      }
      const tTotalStart = performance.now();
      let resampleMs = msg.resampleMs || 0;
      let stftMs = 0;
      let inferenceMs = 0;
      let istftMs = 0;
      let timeToFirstAudioMs = 0;

      try {
        const { meta } = await ensureSession(jobId, false);
        if (jobId !== currentJobId) return;

        const origRate = msg.sampleRate;
        const origLen = msg.origLen || msg.left.length;

        self.postMessage({
          type: 'progress',
          jobId,
          phase: 'separate',
          pct: 2,
          detail: 'Preparing 44.1 kHz Stereo Audio (' + activeProvider + ')...'
        });

        let target44kLen;
        let mix44L;
        let mix44R;
        if (msg.preResampled44k) {
          mix44L = msg.left;
          mix44R = msg.right;
          target44kLen = mix44L.length;
        } else {
          const tRes0 = performance.now();
          target44kLen = origRate === TARGET_SR ? origLen : Math.max(1, Math.round(origLen * (TARGET_SR / origRate)));
          mix44L = resampleSinc(msg.left, origRate, TARGET_SR, target44kLen);
          mix44R = resampleSinc(msg.right, origRate, TARGET_SR, target44kLen);
          resampleMs += performance.now() - tRes0;
        }

        let peak = 0.0;
        for (let i = 0; i < target44kLen; i++) {
          const a = Math.abs(mix44L[i]);
          const b = Math.abs(mix44R[i]);
          if (a > peak) peak = a;
          if (b > peak) peak = b;
        }
        const normScale = peak > 0.95 ? (0.95 / peak) : 1.0;
        if (normScale < 1.0) {
          for (let i = 0; i < target44kLen; i++) {
            mix44L[i] *= normScale;
            mix44R[i] *= normScale;
          }
        }

        const paddedLen = Math.max(CHUNK_SAMPLES, target44kLen + 2 * TRIM);
        const paddedMixL = new Float32Array(paddedLen);
        const paddedMixR = new Float32Array(paddedLen);
        paddedMixL.set(mix44L, TRIM);
        paddedMixR.set(mix44R, TRIM);

        const accL = new Float32Array(paddedLen);
        const accR = new Float32Array(paddedLen);
        const div = new Float32Array(paddedLen);
        const chunkOutL = new Float32Array(CHUNK_SAMPLES);
        const chunkOutR = new Float32Array(CHUNK_SAMPLES);

        const step = Math.floor(CHUNK_SAMPLES * (1.0 - OVERLAP_RATIO));
        const starts = [];
        for (let s = 0; s < paddedLen; s += step) {
          if (s + CHUNK_SAMPLES >= paddedLen) {
            starts.push(Math.max(0, paddedLen - CHUNK_SAMPLES));
            break;
          }
          starts.push(s);
        }
        if (starts.length === 0) starts.push(0);

        const invNorm = normScale < 1.0 ? (1.0 / normScale) : 1.0;
        const postScale = meta.compensate * invNorm;

        const completed = new Uint8Array(starts.length);
        const tempMask = new Uint8Array(starts.length);
        let doneCount = 0;

        // Keep integrated GPUs & mobile locked on single [1,4,3072,256] shader shape (zero recompile stalls);
        // auto-benchmark batch=2/4 only on high-VRAM discrete desktop GPUs.
        const modelBatchCap = activeEngine === 'WebGPU' ? modelBatchLimit(cachedSession) : 1;
        const devMem = runtimeInfo.deviceMemory || (typeof navigator !== 'undefined' && navigator.deviceMemory) || 8;
        const desktopGpuEligible =
          activeEngine === 'WebGPU' &&
          !runtimeInfo.isMobile &&
          !gpuLimitsInfo.isIntegratedIntel &&
          gpuLimitsInfo.maxBufferSize >= 1024 * 1024 * 1024 &&
          devMem > 4 &&
          modelBatchCap >= 2;
        let lockedBatch = 1;
        let benchStage = desktopGpuEligible ? 'probe_b1' : 'locked';
        let b1InfMs = 0;
        let b2PerChunkMs = 0;
        let peakBatchUsed = 1;
        let precomputed = null;
        let slotToggle = 0;

        async function runBatchInference(indices, inBuf) {
          const bCount = indices.length;
          const inView = bCount === 1 && inBuf.length === CHUNK_SPEC_LEN
            ? inBuf
            : inBuf.subarray(0, bCount * CHUNK_SPEC_LEN);
          let outTensor = null;
          let inTensor = new ort.Tensor('float32', inView, [bCount, 4, DIM_F, DIM_T]);
          try {
            const runPromise = cachedSession.run({ [cachedSession.inputNames[0]]: inTensor });
            activeInferencePromise = runPromise;
            // Double-buffer next batch STFT on CPU while GPU executes current batch
            const remainingAfter = starts.length - doneCount - bCount;
            if (benchStage === 'locked' && remainingAfter > 0) {
              tempMask.set(completed);
              for (let b = 0; b < bCount; b++) tempMask[indices[b]] = 1;
              const targetPos = Math.round(playheadOrigSample * (TARGET_SR / origRate)) + TRIM;
              const nextBatchSize = Math.min(lockedBatch, remainingAfter);
              const nextIdx = pickNextChunkIndices(starts, completed, tempMask, nextBatchSize, targetPos);
              if (nextIdx.length > 0) {
                const nextSlot = slotToggle ^ 1;
                const tS0 = performance.now();
                const nextBuf = getStftBuf(nextSlot, nextIdx.length);
                for (let b = 0; b < nextIdx.length; b++) {
                  computeChunkSTFT(paddedMixL, paddedMixR, starts[nextIdx[b]], nextBuf, b * CHUNK_SPEC_LEN);
                }
                stftMs += performance.now() - tS0;
                precomputed = { indices: nextIdx, slot: nextSlot };
              }
            }
            const outMap = await runPromise;
            outTensor = outMap[cachedSession.outputNames[0]];
          } finally {
            activeInferencePromise = null;
            try { if (inTensor && typeof inTensor.dispose === 'function') inTensor.dispose(); } catch (_) {}
          }
          return outTensor;
        }

        while (doneCount < starts.length) {
          if (jobId !== currentJobId) return;

          let desiredBatch = 1;
          if (benchStage === 'probe_b1') desiredBatch = 1;
          else if (benchStage === 'probe_b2') desiredBatch = Math.min(2, starts.length - doneCount);
          else if (benchStage === 'probe_b4') desiredBatch = Math.min(4, starts.length - doneCount);
          else desiredBatch = Math.min(lockedBatch, starts.length - doneCount);

          const target44kPos = Math.round(playheadOrigSample * (TARGET_SR / origRate)) + TRIM;
          const batchIndices = pickNextChunkIndices(starts, completed, null, desiredBatch, target44kPos);
          if (batchIndices.length === 0) break;
          const bCount = batchIndices.length;
          if (bCount > peakBatchUsed) peakBatchUsed = bCount;

          const pctBefore = Math.max(3, Math.round((doneCount / starts.length) * 94) + 2);
          const liveTag = doneCount > 0 ? ' · Live Ready' : '';
          const engineText = activeEngine === 'WebGPU'
            ? ('WebGPU · Batch ' + bCount + liveTag)
            : (activeProvider + liveTag);
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'separate',
            pct: pctBefore,
            liveReady: doneCount > 0,
            engineLabel: engineText,
            detail: 'Separating Vocals & Beat (' + engineText + '): ' + pctBefore + '%'
          });

          let activeSlot = slotToggle;
          let inBuf;
          if (
            precomputed &&
            precomputed.indices.length === bCount &&
            precomputed.indices.every((v, k) => v === batchIndices[k])
          ) {
            activeSlot = precomputed.slot;
            slotToggle = activeSlot;
            inBuf = getStftBuf(activeSlot, bCount);
          } else {
            const tStft0 = performance.now();
            inBuf = getStftBuf(activeSlot, bCount);
            for (let b = 0; b < bCount; b++) {
              computeChunkSTFT(paddedMixL, paddedMixR, starts[batchIndices[b]], inBuf, b * CHUNK_SPEC_LEN);
            }
            stftMs += performance.now() - tStft0;
          }
          precomputed = null;

          const tInf0 = performance.now();
          let outTensor = null;
          let recoveredFallback = false;
          try {
            outTensor = await runBatchInference(batchIndices, inBuf);
          } catch (runErr) {
            precomputed = null;
            if (activeEngine === 'WebGPU' && bCount > 1) {
              console.warn('[NeuralStemWorker] Batched WebGPU run failed (batch=' + bCount + '), locking batch=1:', runErr);
              lockedBatch = 1;
              benchStage = 'locked';
              continue;
            }
            if (activeEngine === 'WebGPU') {
              console.warn('[NeuralStemWorker] WebGPU inference error / device lost, switching to WASM:', runErr);
              try { if (typeof cachedSession.release === 'function') await cachedSession.release(); } catch (_) {}
              const modelBuf = await fetchModelWithProgress(meta, jobId);
              cachedSession = await ort.InferenceSession.create(new Uint8Array(modelBuf), createWasmOptions(activeThreads));
              activeEngine = 'WASM';
              activeProvider = cpuLabel(activeThreads);
              lockedBatch = 1;
              benchStage = 'locked';
              recoveredFallback = true;
              outTensor = await runBatchInference(batchIndices, inBuf);
            } else {
              throw runErr;
            }
          }
          const batchInfMs = performance.now() - tInf0;
          inferenceMs += batchInfMs;

          if (!recoveredFallback) {
            if (benchStage === 'probe_b1') {
              b1InfMs = batchInfMs;
              const rem = starts.length - (doneCount + bCount);
              if (desktopGpuEligible && rem >= 2 && gpuLimitsInfo.maxBufferSize >= 256 * 1024 * 1024) {
                benchStage = 'probe_b2';
              } else {
                lockedBatch = 1;
                benchStage = 'locked';
              }
            } else if (benchStage === 'probe_b2') {
              b2PerChunkMs = batchInfMs / Math.max(1, bCount);
              if (bCount >= 2 && b2PerChunkMs < b1InfMs * 0.90) {
                lockedBatch = 2;
                const rem = starts.length - (doneCount + bCount);
                if (
                  !gpuLimitsInfo.isIntegratedIntel &&
                  gpuLimitsInfo.maxBufferSize >= 1024 * 1024 * 1024 &&
                  modelBatchCap >= 4 &&
                  rem >= 4
                ) {
                  benchStage = 'probe_b4';
                } else {
                  benchStage = 'locked';
                }
              } else {
                lockedBatch = 1;
                benchStage = 'locked';
              }
            } else if (benchStage === 'probe_b4') {
              const b4PerChunkMs = batchInfMs / Math.max(1, bCount);
              lockedBatch = (bCount >= 4 && b4PerChunkMs < b2PerChunkMs * 0.90) ? 4 : 2;
              benchStage = 'locked';
            }
          }

          if (jobId !== currentJobId) {
            try { if (outTensor && typeof outTensor.dispose === 'function') outTensor.dispose(); } catch (_) {}
            return;
          }

          const outData = typeof outTensor.getData === 'function' ? await outTensor.getData() : outTensor.data;
          const tIstft0 = performance.now();
          const streamedSlices = [];
          for (let b = 0; b < bCount; b++) {
            const cIdx = batchIndices[b];
            const start = starts[cIdx];
            computeChunkISTFT(outData, b * CHUNK_SPEC_LEN, chunkOutL, chunkOutR);
            for (let i = 0; i < CHUNK_SAMPLES; i++) {
              const p = start + i;
              if (p < paddedLen) {
                const w = chunkHann[i];
                accL[p] += chunkOutL[i] * w;
                accR[p] += chunkOutR[i] * w;
                div[p] += w;
              }
            }
            completed[cIdx] = 1;
            doneCount += 1;

            // Map completed chunk window [start..start+CHUNK_SAMPLES) to original sample range
            const cStart44 = Math.max(0, start - TRIM);
            const cEnd44 = Math.min(target44kLen, start + CHUNK_SAMPLES - TRIM);
            const origStart = cStart44 <= 0 ? 0 : Math.floor(cStart44 * (origRate / TARGET_SR));
            const origEnd = cEnd44 >= target44kLen
              ? origLen
              : Math.min(origLen, Math.ceil(cEnd44 * (origRate / TARGET_SR)));
            const res = resampleSincSlice(accL, accR, div, TRIM, target44kLen, postScale, origStart, origEnd, TARGET_SR, origRate);
            streamedSlices.push({ origStart, origEnd, vocalL: res.vocalL, vocalR: res.vocalR });
          }
          try { if (outTensor && typeof outTensor.dispose === 'function') outTensor.dispose(); } catch (_) {}
          istftMs += performance.now() - tIstft0;

          if (timeToFirstAudioMs === 0 && streamedSlices.length > 0) {
            timeToFirstAudioMs = performance.now() - tTotalStart;
          }

          for (let s = 0; s < streamedSlices.length; s++) {
            const sl = streamedSlices[s];
            self.postMessage(
              {
                type: 'chunk',
                jobId,
                origStart: sl.origStart,
                origEnd: sl.origEnd,
                vocalL: sl.vocalL,
                vocalR: sl.vocalR,
                doneCount,
                totalCount: starts.length,
                engine: activeEngine,
                provider: activeProvider,
                batchSize: bCount
              },
              [sl.vocalL.buffer, sl.vocalR.buffer]
            );
          }

          const pctAfter = Math.min(98, Math.round((doneCount / starts.length) * 95) + 3);
          const doneText = activeEngine === 'WebGPU'
            ? ('WebGPU · Batch ' + lockedBatch + ' · Live Ready')
            : (activeProvider + ' · Live Ready');
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'separate',
            pct: pctAfter,
            liveReady: true,
            engineLabel: doneText,
            detail: 'Separating Vocals & Beat (' + doneText + '): ' + pctAfter + '%'
          });

          slotToggle ^= 1;
          // Yield one display frame so browser compositor & UI scrolling stay smooth on shared GPUs
          if (activeEngine === 'WebGPU' && doneCount < starts.length) {
            await new Promise((r) => setTimeout(r, 14));
          }
        }

        const totalMs = performance.now() - tTotalStart;
        self.postMessage({
          type: 'done',
          jobId,
          modelName: meta.name,
          engine: activeEngine,
          provider: activeProvider,
          stats: {
            platform: runtimeInfo.platformLabel || runtimeInfo.os || 'Browser',
            engine: activeEngine,
            providerDetail: activeEngine === 'WebGPU'
              ? ('WebGPU' + (gpuLimitsInfo.hasF16 ? ' (f16)' : '') + ' / ' + activeThreads + 'T')
              : (activeProvider + ' (COI:' + (Boolean((typeof self !== 'undefined' && self.crossOriginIsolated) || runtimeInfo.crossOriginIsolated)) + ')'),
            crossOriginIsolated: Boolean((typeof self !== 'undefined' && self.crossOriginIsolated) || runtimeInfo.crossOriginIsolated),
            threads: activeThreads,
            batchSize: peakBatchUsed,
            chunks: starts.length,
            timeToFirstAudioMs: Math.round(timeToFirstAudioMs),
            resampleMs: Math.round(resampleMs),
            stftMs: Math.round(stftMs),
            inferenceMs: Math.round(inferenceMs),
            istftMs: Math.round(istftMs),
            totalMs: Math.round(totalMs)
          }
        });
      } catch (err) {
        if (jobId !== currentJobId) return;
        self.postMessage({
          type: 'error',
          jobId,
          message: err && err.message ? err.message : String(err)
        });
      }
    };
  `;

  // --- Engine 3A: Preserved Airy Parallel LR4 112 Hz Studio Bass Add-On (Main Path Companion) ---
  const AIRY_BASS_CORE_SRC = `
    ${BIQUAD_DF2T_SRC}
    class AiryBassAddonCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        const Q_BUTT = Math.SQRT1_2;

        // Phase-Coherent LR4 Crossover at 112 Hz
        this.lp1 = new BiquadDF2T('lowpass', 112.0, Q_BUTT, 0, this.sr);
        this.lp2 = new BiquadDF2T('lowpass', 112.0, Q_BUTT, 0, this.sr);
        this.hp1 = new BiquadDF2T('highpass', 112.0, Q_BUTT, 0, this.sr);
        this.hp2 = new BiquadDF2T('highpass', 112.0, Q_BUTT, 0, this.sr);

        this.subCleaner = new BiquadDF2T('highpass', 26.0, Q_BUTT, 0, this.sr);
        this.airySubBell = new BiquadDF2T('peaking', 48.0, 0.75, 4.5, this.sr);
        this.kickWeightBell = new BiquadDF2T('peaking', 78.0, 0.90, 2.2, this.sr);
        this.sealLpf = new BiquadDF2T('lowpass', 118.0, Q_BUTT, 0, this.sr);

        this.bloomAtk = 1.0 - Math.exp(-1.0 / (0.006 * this.sr));
        this.bloomRel = 1.0 - Math.exp(-1.0 / (0.095 * this.sr));
        this.bloomSlow = 1.0 - Math.exp(-1.0 / (0.350 * this.sr));
        this.envFast = 0.0;
        this.envAvg = 0.0;

        this.subIsoHp = new BiquadDF2T('highpass', 32.0, Q_BUTT, 0, this.sr);
        this.subIsoLp = new BiquadDF2T('lowpass', 75.0, Q_BUTT, 0, this.sr);
        this.harmLpf = new BiquadDF2T('lowpass', 145.0, Q_BUTT, 0, this.sr);
        this.harmDcCoef = Math.exp(-2.0 * Math.PI * 24.0 / this.sr);
        this.harmDcXL = 0; this.harmDcYL = 0;
        this.harmDcXR = 0; this.harmDcYR = 0;

        this.guardAtk = 1.0 - Math.exp(-1.0 / (0.003 * this.sr));
        this.guardRel = 1.0 - Math.exp(-1.0 / (0.075 * this.sr));
        this.guardEnv = 0.0;

        this.amtSmooth = 0.0;
        this.amtCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
      }

      processBlock(inL, inR, outL, outR, targetAmt) {
        const len = outL.length;

        // Always keep crossover filters warmed so parallel path stays phase-aligned
        const lp1 = this.lp1, lp2 = this.lp2;
        const hp1 = this.hp1, hp2 = this.hp2;
        const subCleaner = this.subCleaner;
        const airySubBell = this.airySubBell;
        const kickWeightBell = this.kickWeightBell;
        const sealLpf = this.sealLpf;
        const subIsoHp = this.subIsoHp, subIsoLp = this.subIsoLp, harmLpf = this.harmLpf;

        const bAtk = this.bloomAtk, bRel = this.bloomRel, bSlow = this.bloomSlow;
        const gAtk = this.guardAtk, gRel = this.guardRel;
        const dcC = this.harmDcCoef;
        const aCoef = this.amtCoef;

        for (let i = 0; i < len; i++) {
          this.amtSmooth += aCoef * (targetAmt - this.amtSmooth);
          const amt = this.amtSmooth;

          const xL = inL[i];
          const xR = inR[i];

          const highL = hp2.procL(hp1.procL(xL));
          const highR = hp2.procR(hp1.procR(xR));
          const lowL = lp2.procL(lp1.procL(xL));
          const lowR = lp2.procR(lp1.procR(xR));

          if (amt <= 0.0004) {
            outL[i] = highL + lowL;
            outR[i] = highR + lowR;
            continue;
          }

          let aL = subCleaner.procL(lowL);
          let aR = subCleaner.procR(lowR);

          aL = sealLpf.procL(kickWeightBell.procL(airySubBell.procL(aL)));
          aR = sealLpf.procR(kickWeightBell.procR(airySubBell.procR(aR)));

          const beatMag = 0.5 * (Math.abs(lowL) + Math.abs(lowR));
          this.envFast += (beatMag > this.envFast ? bAtk : bRel) * (beatMag - this.envFast);
          this.envAvg += bSlow * (beatMag - this.envAvg);
          const transientRatio = Math.max(0.0, Math.min(1.0, (this.envFast - this.envAvg) * 3.5));
          const bloomFactor = 1.0 + 0.25 * transientRatio;

          const sL = subIsoLp.procL(subIsoHp.procL(lowL));
          const sR = subIsoLp.procR(subIsoHp.procR(lowR));
          const sqL = sL * sL * 1.4;
          const sqR = sR * sR * 1.4;
          const hDcL = sqL - this.harmDcXL + dcC * this.harmDcYL;
          this.harmDcXL = sqL; this.harmDcYL = hDcL;
          const hDcR = sqR - this.harmDcXR + dcC * this.harmDcYR;
          this.harmDcXR = sqR; this.harmDcYR = hDcR;
          const warmL = harmLpf.procL(hDcL);
          const warmR = harmLpf.procR(hDcR);

          // Scaled tastefully so Airy transient bloom integrates seamlessly with the parallel Velvet Sub-Octave chain
          const drive = 0.82 * Math.pow(amt, 0.85) * bloomFactor;
          const addL = (aL + warmL * (0.11 * amt)) * drive;
          const addR = (aR + warmR * (0.11 * amt)) * drive;

          const addPeak = Math.max(Math.abs(addL), Math.abs(addR));
          this.guardEnv += (addPeak > this.guardEnv ? gAtk : gRel) * (addPeak - this.guardEnv);
          let guardGain = 1.0;
          if (this.guardEnv > 0.55) {
            const over = this.guardEnv - 0.55;
            const targetPeak = 0.55 + (over / (1.0 + over * 2.4));
            guardGain = targetPeak / this.guardEnv;
          }

          outL[i] = highL + lowL + addL * guardGain;
          outR[i] = highR + lowR + addR * guardGain;
        }
      }
    }
  `;

  // --- Engine 3B: Velvet Sub-Harmonic Frequency-Tracking Synthesizer (45-90 Hz -> 25-45 Hz Sine) ---
  const VELVET_SUB_SYNTH_CORE_SRC = `
    ${BIQUAD_DF2T_SRC}
    class VelvetSubSynthCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        const Q_BUTT = Math.SQRT1_2;

        // Isolate 45 Hz - 90 Hz fundamental region for clean frequency tracking
        this.trackHp = new BiquadDF2T('highpass', 45.0, Q_BUTT, 0, this.sr);
        this.trackLp = new BiquadDF2T('lowpass', 90.0, Q_BUTT, 0, this.sr);

        // Post-synthesis shaping for pure 25 Hz - 45 Hz sub-octave sine
        this.subHp = new BiquadDF2T('highpass', 24.0, Q_BUTT, 0, this.sr);
        this.subLp = new BiquadDF2T('lowpass', 48.0, Q_BUTT, 0, this.sr);

        this.minPeriod = this.sr / 92.0; // ~90 Hz fundamental
        this.maxPeriod = this.sr / 44.0; // ~45 Hz fundamental
        this.minInc = (2.0 * Math.PI * 25.0) / this.sr;
        this.maxInc = (2.0 * Math.PI * 45.0) / this.sr;

        this.prevTrack = 0.0;
        this.sampleCounter = 0.0;
        this.lastCrossTime = 0.0;
        this.p0 = this.sr / 64.0;
        this.p1 = this.sr / 64.0;
        this.p2 = this.sr / 64.0;

        this.phase = 0.0;
        this.phaseInc = (2.0 * Math.PI * 32.0) / this.sr;
        this.targetInc = this.phaseInc;
        this.incSmooth = 1.0 - Math.exp(-1.0 / (0.018 * this.sr));

        this.envAtk = 1.0 - Math.exp(-1.0 / (0.010 * this.sr));
        this.envRel = 1.0 - Math.exp(-1.0 / (0.075 * this.sr));
        this.fundEnv = 0.0;
        this.confidence = 0.0;
        this.confAtk = 1.0 - Math.exp(-1.0 / (0.022 * this.sr));
        this.confRel = 1.0 - Math.exp(-1.0 / (0.055 * this.sr));

        this.amtSmooth = 0.0;
        this.amtCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
      }

      median3(a, b, c) {
        if ((a >= b && a <= c) || (a <= b && a >= c)) return a;
        if ((b >= a && b <= c) || (b <= a && b >= c)) return b;
        return c;
      }

      processBlock(inL, inR, outL, outR, targetAmt) {
        const len = outL.length;
        const trackHp = this.trackHp, trackLp = this.trackLp;
        const subHp = this.subHp, subLp = this.subLp;

        for (let i = 0; i < len; i++) {
          this.amtSmooth += this.amtCoef * (targetAmt - this.amtSmooth);
          const amt = this.amtSmooth;

          const xL = inL[i];
          const xR = inR[i];
          const mono = 0.5 * (xL + xR);

          // 45-90 Hz fundamental isolation
          const fSig = trackLp.procL(trackHp.procL(mono));
          const absF = Math.abs(fSig);
          this.fundEnv += (absF > this.fundEnv ? this.envAtk : this.envRel) * (absF - this.fundEnv);

          this.sampleCounter += 1.0;

          // Positive-going fractional zero-crossing period detection with median rejection
          if (this.prevTrack <= 0.0 && fSig > 0.0 && this.fundEnv > 0.005) {
            const frac = -this.prevTrack / Math.max(1e-9, fSig - this.prevTrack);
            const crossTime = (this.sampleCounter - 1.0) + frac;
            const period = crossTime - this.lastCrossTime;
            this.lastCrossTime = crossTime;

            if (period >= this.minPeriod && period <= this.maxPeriod) {
              this.p0 = this.p1;
              this.p1 = this.p2;
              this.p2 = period;
              const medPeriod = this.median3(this.p0, this.p1, this.p2);
              const spread = Math.abs(period - medPeriod) / Math.max(1.0, medPeriod);

              // Sub-octave angular increment: 2*pi / (2 * medPeriod) = pi / medPeriod
              const candInc = Math.PI / medPeriod;
              this.targetInc = Math.max(this.minInc, Math.min(this.maxInc, candInc));

              if (spread < 0.22) {
                this.confidence += (1.0 - this.confidence) * 0.45;
              }
            }
          }
          this.prevTrack = fSig;

          // Decay tracking confidence if signal drops below threshold or stops crossing
          const sinceCross = this.sampleCounter - this.lastCrossTime;
          const activeTrack = this.fundEnv > 0.006 && sinceCross < this.maxPeriod * 2.2;
          const targetConf = activeTrack ? Math.min(1.0, (this.fundEnv - 0.005) * 40.0) : 0.0;
          this.confidence += (targetConf > this.confidence ? this.confAtk : this.confRel) * (targetConf - this.confidence);

          this.phaseInc += this.incSmooth * (this.targetInc - this.phaseInc);
          this.phase += this.phaseInc;
          if (this.phase >= 6.283185307179586) this.phase -= 6.283185307179586;

          // Pure 25-45 Hz sine wave scaled to fundamental envelope & confidence
          const rawSub = Math.sin(this.phase) * this.fundEnv * 1.35 * this.confidence;
          const cleanSub = subLp.procL(subHp.procL(rawSub));

          // Subtle blend underneath original bass: -12 dB (0.251) up to -6 dB (0.501) relative to sub signal
          const subOctaveBlend = amt > 0.001 ? (0.251 + 0.250 * amt) * Math.min(1.0, amt * 3.0) : 0.0;

          outL[i] = xL + cleanSub * subOctaveBlend;
          outR[i] = xR + cleanSub * subOctaveBlend;
        }
      }
    }
  `;

  // --- Engine 4: Flagship Hybrid Spatial Reverb (4 Profiles, Pre-Delay, Wet Mud Cut, Sidechain Ducking) ---
  const DATTORRO_CORE_SRC = `
    ${BIQUAD_DF2T_SRC}
    const REVERB_PROFILES = {
      plate: { bwMin: 5200, bwMax: 6800, decayBase: 0.56, decaySpan: 0.28, dampBase: 0.14, dampSpan: 0.18, widthBase: 1.10, widthSpan: 0.35, erMix: 0.35, defaultPreMs: 18 },
      hall:  { bwMin: 3600, bwMax: 5200, decayBase: 0.66, decaySpan: 0.27, dampBase: 0.20, dampSpan: 0.26, widthBase: 1.25, widthSpan: 0.50, erMix: 0.62, defaultPreMs: 35 },
      room:  { bwMin: 4000, bwMax: 5600, decayBase: 0.38, decaySpan: 0.26, dampBase: 0.22, dampSpan: 0.24, widthBase: 0.95, widthSpan: 0.28, erMix: 0.72, defaultPreMs: 8 },
      lofi:  { bwMin: 2400, bwMax: 3800, decayBase: 0.60, decaySpan: 0.29, dampBase: 0.24, dampSpan: 0.30, widthBase: 1.15, widthSpan: 0.50, erMix: 0.55, defaultPreMs: 26 }
    };

    class Dattorro3DLoFiCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        const scale = this.sr / 29761.0;
        const s = (n) => Math.max(1, Math.round(n * scale));
        const pow2 = (n) => { let p = 64; while (p < n + 64) p <<= 1; return p; };
        const makeLine = (maxLen) => {
          const size = pow2(maxLen);
          return { buf: new Float32Array(size), mask: size - 1, wp: 0 };
        };

        this.preMax = Math.max(64, Math.round(0.085 * this.sr));
        this.preL = makeLine(this.preMax);
        this.preR = makeLine(this.preMax);
        this.preLenFloat = Math.max(1.0, 0.026 * this.sr);

        this.hpCoef = Math.exp(-2.0 * Math.PI * 175.0 / this.sr);
        this.hpXL = 0; this.hpYL = 0;
        this.hpXR = 0; this.hpYR = 0;

        this.erLineL = makeLine(Math.round(0.045 * this.sr));
        this.erLineR = makeLine(Math.round(0.045 * this.sr));
        this.erTapsL = [0.0062, 0.0114, 0.0178, 0.0231, 0.0289, 0.0338].map(t => Math.round(t * this.sr));
        this.erTapsR = [0.0067, 0.0121, 0.0172, 0.0239, 0.0283, 0.0345].map(t => Math.round(t * this.sr));
        this.itdSamples = Math.max(1, Math.round(0.00045 * this.sr));
        this.headShadowL = 0;
        this.headShadowR = 0;

        this.inApLen = [s(142), s(107), s(379), s(277)];
        this.inApGain = [0.74, 0.74, 0.62, 0.62];
        this.inAp = this.inApLen.map(len => makeLine(len));

        this.excursion = Math.max(1, Math.round(14 * scale));
        this.modApLBase = s(672);
        this.modApRBase = s(908);
        this.modApL = makeLine(this.modApLBase + this.excursion + 4);
        this.modApR = makeLine(this.modApRBase + this.excursion + 4);

        this.delL1Len = s(4453);
        this.delR1Len = s(4217);
        this.delL1 = makeLine(this.delL1Len);
        this.delR1 = makeLine(this.delR1Len);

        this.apL2Len = s(1800);
        this.apR2Len = s(2656);
        this.apL2 = makeLine(this.apL2Len);
        this.apR2 = makeLine(this.apR2Len);

        this.delL2Len = s(3720);
        this.delR2Len = s(3163);
        this.delL2 = makeLine(this.delL2Len);
        this.delR2 = makeLine(this.delR2Len);

        this.tapsL = { r1a: s(266), r1b: s(2974), apR2: s(1913), r2: s(1996), l1: s(1990), apL2: s(187), l2: s(1066) };
        this.tapsR = { l1a: s(353), l1b: s(3627), apL2: s(1228), l2: s(2673), r1: s(2111), apR2: s(335), r2: s(121) };

        this.bwState = 0;
        this.dampL = 0;
        this.dampR = 0;
        this.tankL = 0;
        this.tankR = 0;

        this.dcCoef = Math.exp(-2.0 * Math.PI * 18.0 / this.sr);
        this.dcXL = 0; this.dcYL = 0;
        this.dcXR = 0; this.dcYR = 0;

        this.lowMonoCoef = 1.0 - Math.exp(-2.0 * Math.PI * 200.0 / this.sr);
        this.sideLow = 0;

        this.wetMudCut = new BiquadDF2T('peaking', 300.0, 0.9, -3.0, this.sr);
        this.duckKeyBp = new BiquadDF2T('bandpass', 1200.0, 0.70, 0.0, this.sr);
        this.duckAtk = 1.0 - Math.exp(-1.0 / (0.005 * this.sr));
        this.duckRel = 1.0 - Math.exp(-1.0 / (0.160 * this.sr));
        this.duckEnv = 0.0;
        this.lastDuckGain = 1.0;

        this.lfoL = 0;
        this.lfoR = Math.PI * 0.5;
        this.orbitPhase = 0;
        this.lfoIncL = (2.0 * Math.PI * 0.41) / this.sr;
        this.lfoIncR = (2.0 * Math.PI * 0.59) / this.sr;
        this.orbitInc = (2.0 * Math.PI * 0.14) / this.sr;

        this.profile = 'lofi';
        this.mixSmooth = 0.0;
      }

      setProfile(name) {
        if (REVERB_PROFILES[name]) this.profile = name;
      }

      readTap(line, d) { return line.buf[(line.wp - d) & line.mask]; }
      readFrac(line, d) {
        const idx = line.wp - d;
        const i0 = Math.floor(idx);
        const f = idx - i0;
        const y0 = line.buf[i0 & line.mask];
        return y0 + f * (line.buf[(i0 + 1) & line.mask] - y0);
      }
      writeLine(line, v) { line.buf[line.wp] = v; line.wp = (line.wp + 1) & line.mask; }
      allpass(line, len, g, x) {
        const d = this.readTap(line, len);
        const v = x - g * d;
        this.writeLine(line, v);
        return d + g * v;
      }
      modAllpass(line, dFloat, g, x) {
        const d = this.readFrac(line, dFloat);
        const v = x - g * d;
        this.writeLine(line, v);
        return d + g * v;
      }

      processBlock(inL, inR, outL, outR, targetMix, duckAmt = 0.35, preDelayMs = 26, keyL = null, keyR = null) {
        const len = outL.length;
        if (targetMix <= 0.0005 && this.mixSmooth <= 0.0005) {
          this.lastDuckGain = 1.0;
          for (let i = 0; i < len; i++) {
            outL[i] = inL[i];
            outR[i] = inR[i];
          }
          return;
        }

        const prof = REVERB_PROFILES[this.profile] || REVERB_PROFILES.lofi;
        const targetPre = Math.max(1.0, Math.min(this.preMax - 2.0, (Math.max(0, Math.min(80, preDelayMs)) / 1000.0) * this.sr));
        const hpC = this.hpCoef;
        const dcC = this.dcCoef;
        const lowC = this.lowMonoCoef;
        const hasExtKey = Boolean(keyL && keyR);

        for (let i = 0; i < len; i++) {
          this.mixSmooth += 0.002 * (targetMix - this.mixSmooth);
          this.preLenFloat += 0.002 * (targetPre - this.preLenFloat);
          const m = this.mixSmooth;
          const dryL = inL[i];
          const dryR = inR[i];

          const kSig = hasExtKey ? 0.5 * (keyL[i] + keyR[i]) : this.duckKeyBp.procL(0.5 * (dryL + dryR));
          const kAbs = kSig < 0 ? -kSig : kSig;
          this.duckEnv += (kAbs > this.duckEnv ? this.duckAtk : this.duckRel) * (kAbs - this.duckEnv);
          const dNorm = Math.max(0.0, Math.min(1.0, (this.duckEnv - 0.025) * 6.0));
          const duckGain = (duckAmt > 0.001 && dNorm > 0.0001)
            ? Math.pow(10.0, (-6.5 * dNorm * duckAmt) / 20.0)
            : 1.0;
          this.lastDuckGain = duckGain;

          const hL = dryL - this.hpXL + hpC * this.hpYL;
          this.hpXL = dryL; this.hpYL = Math.abs(hL) > 1e-20 ? hL : 0.0;
          const hR = dryR - this.hpXR + hpC * this.hpYR;
          this.hpXR = dryR; this.hpYR = Math.abs(hR) > 1e-20 ? hR : 0.0;

          const pL = this.readFrac(this.preL, this.preLenFloat);
          const pR = this.readFrac(this.preR, this.preLenFloat);
          this.writeLine(this.preL, hL);
          this.writeLine(this.preR, hR);

          this.writeLine(this.erLineL, pL);
          this.writeLine(this.erLineR, pR);
          const erL = 0.22 * (
            this.readTap(this.erLineL, this.erTapsL[0]) * 0.90 -
            this.readTap(this.erLineR, this.erTapsL[1] + this.itdSamples) * 0.72 +
            this.readTap(this.erLineL, this.erTapsL[2]) * 0.65 -
            this.readTap(this.erLineR, this.erTapsL[3] + this.itdSamples) * 0.55 +
            this.readTap(this.erLineL, this.erTapsL[4]) * 0.48 -
            this.readTap(this.erLineR, this.erTapsL[5]) * 0.40
          );
          const erR = 0.22 * (
            this.readTap(this.erLineR, this.erTapsR[0]) * 0.90 -
            this.readTap(this.erLineL, this.erTapsR[1] + this.itdSamples) * 0.72 +
            this.readTap(this.erLineR, this.erTapsR[2]) * 0.65 -
            this.readTap(this.erLineL, this.erTapsR[3] + this.itdSamples) * 0.55 +
            this.readTap(this.erLineR, this.erTapsR[4]) * 0.48 -
            this.readTap(this.erLineL, this.erTapsR[5]) * 0.40
          );
          this.headShadowL += 0.35 * (erL - this.headShadowL);
          this.headShadowR += 0.35 * (erR - this.headShadowR);

          const bwHz = prof.bwMax - (prof.bwMax - prof.bwMin) * m;
          const bwCoef = 1.0 - Math.exp(-2.0 * Math.PI * bwHz / this.sr);
          const monoIn = 0.5 * (pL + pR);
          this.bwState += bwCoef * (monoIn - this.bwState);
          let diff = Math.abs(this.bwState) > 1e-20 ? this.bwState : 0.0;

          diff = this.allpass(this.inAp[0], this.inApLen[0], this.inApGain[0], diff);
          diff = this.allpass(this.inAp[1], this.inApLen[1], this.inApGain[1], diff);
          diff = this.allpass(this.inAp[2], this.inApLen[2], this.inApGain[2], diff);
          diff = this.allpass(this.inAp[3], this.inApLen[3], this.inApGain[3], diff);

          this.lfoL += this.lfoIncL; if (this.lfoL >= 6.283185307) this.lfoL -= 6.283185307;
          this.lfoR += this.lfoIncR; if (this.lfoR >= 6.283185307) this.lfoR -= 6.283185307;
          this.orbitPhase += this.orbitInc; if (this.orbitPhase >= 6.283185307) this.orbitPhase -= 6.283185307;

          const decay = prof.decayBase + prof.decaySpan * m;
          const damp = prof.dampBase + prof.dampSpan * m;

          let tL = diff + decay * this.tankR;
          tL = this.modAllpass(this.modApL, this.modApLBase + Math.sin(this.lfoL) * this.excursion, -0.68, tL);
          this.writeLine(this.delL1, tL);
          tL = this.readTap(this.delL1, this.delL1Len);
          this.dampL = tL * (1.0 - damp) + this.dampL * damp;
          tL = this.dampL * decay;
          tL = this.allpass(this.apL2, this.apL2Len, 0.48, tL);
          this.writeLine(this.delL2, tL);
          tL = this.readTap(this.delL2, this.delL2Len);
          const yL = tL - this.dcXL + dcC * this.dcYL;
          this.dcXL = tL; this.dcYL = yL;

          let tR = diff + decay * this.tankL;
          tR = this.modAllpass(this.modApR, this.modApRBase + Math.sin(this.lfoR) * this.excursion, -0.68, tR);
          this.writeLine(this.delR1, tR);
          tR = this.readTap(this.delR1, this.delR1Len);
          this.dampR = tR * (1.0 - damp) + this.dampR * damp;
          tR = this.dampR * decay;
          tR = this.allpass(this.apR2, this.apR2Len, 0.48, tR);
          this.writeLine(this.delR2, tR);
          tR = this.readTap(this.delR2, this.delR2Len);
          const yR = tR - this.dcXR + dcC * this.dcYR;
          this.dcXR = tR; this.dcYR = yR;

          this.tankL = (Math.abs(yL) > 1e-18 && yL === yL) ? yL : 0.0;
          this.tankR = (Math.abs(yR) > 1e-18 && yR === yR) ? yR : 0.0;

          const tailL = 0.62 * (
            this.readTap(this.delR1, this.tapsL.r1a) + this.readTap(this.delR1, this.tapsL.r1b) -
            this.readTap(this.apR2, this.tapsL.apR2) + this.readTap(this.delR2, this.tapsL.r2) -
            this.readTap(this.delL1, this.tapsL.l1) - this.readTap(this.apL2, this.tapsL.apL2) -
            this.readTap(this.delL2, this.tapsL.l2)
          ) + this.headShadowL * prof.erMix;

          const tailR = 0.62 * (
            this.readTap(this.delL1, this.tapsR.l1a) + this.readTap(this.delL1, this.tapsR.l1b) -
            this.readTap(this.apL2, this.tapsR.apL2) + this.readTap(this.delL2, this.tapsR.l2) -
            this.readTap(this.delR1, this.tapsR.r1) - this.readTap(this.apR2, this.tapsR.apR2) -
            this.readTap(this.delR2, this.tapsR.r2)
          ) + this.headShadowR * prof.erMix;

          const mid = 0.5 * (tailL + tailR);
          const side = 0.5 * (tailL - tailR);
          this.sideLow += lowC * (side - this.sideLow);
          const sideHigh = side - this.sideLow;
          const width = prof.widthBase + prof.widthSpan * m;
          const orbit = 0.10 * Math.sin(this.orbitPhase);
          let wL = (mid * 0.85 + sideHigh * width + this.sideLow * 0.5) * (1.0 + orbit);
          let wR = (mid * 0.85 - sideHigh * width - this.sideLow * 0.5) * (1.0 - orbit);

          wL = this.wetMudCut.procL(wL);
          wR = this.wetMudCut.procR(wR);

          const wetGain = Math.pow(m, 0.82) * 1.15 * duckGain;
          const dryGain = 1.0 - 0.38 * m * m;

          outL[i] = dryL * dryGain + wL * wetGain;
          outR[i] = dryR * dryGain + wR * wetGain;
        }
      }
    }
  `;

  // --- Engine 5: Calibrated 3-Band Adaptive High-Frequency Smoothness & De-Harshing ---
  const HF_SMOOTHNESS_CORE_SRC = `
    ${BIQUAD_DF2T_SRC}
    class HighFreqSmoothnessCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;

        // Stereo-linked sidechain detectors (1 kHz midband reference vs. 3.4 kHz presence, 6.8 kHz sibilance, 9.5 kHz+ air)
        this.refBp = new BiquadDF2T('bandpass', 1000.0, 0.65, 0, this.sr);
        this.presBp = new BiquadDF2T('bandpass', 3400.0, 1.20, 0, this.sr);
        this.sibBp = new BiquadDF2T('bandpass', 6800.0, 1.15, 0, this.sr);
        this.airHp = new BiquadDF2T('highpass', 9500.0, 0.707, 0, this.sr);

        // Smooth dynamic EQ stages (exact 0 dB unity bypass when reduction === 0)
        this.presEq = new BiquadDF2T('peaking', 3400.0, 1.20, 0.0, this.sr);
        this.sibEq = new BiquadDF2T('peaking', 6800.0, 1.15, 0.0, this.sr);
        this.airShelf = new BiquadDF2T('highshelf', 10500.0, 0.707, 0.0, this.sr);

        this.refAtk = 1.0 - Math.exp(-1.0 / (0.012 * this.sr));
        this.refRel = 1.0 - Math.exp(-1.0 / (0.120 * this.sr));
        this.hfAtk = 1.0 - Math.exp(-1.0 / (0.0025 * this.sr));
        this.hfRel = 1.0 - Math.exp(-1.0 / (0.055 * this.sr));
        this.grAtk = 1.0 - Math.exp(-1.0 / (0.003 * this.sr));
        this.grRel = 1.0 - Math.exp(-1.0 / (0.070 * this.sr));

        this.refSq = 0.0;
        this.presSq = 0.0;
        this.sibSq = 0.0;
        this.airSq = 0.0;

        this.presGrDb = 0.0;
        this.sibGrDb = 0.0;
        this.airGrDb = 0.0;

        this.amtSmooth = 0.0;
        this.revSmooth = 0.0;
        this.paramCoef = 1.0 - Math.exp(-1.0 / (0.030 * this.sr));
        this.ctrlStep = 4;
        this.ctrlCount = 0;
      }

      softExcess(val, thresh, knee) {
        const halfK = knee * 0.5;
        if (val <= thresh - halfK) return 0.0;
        if (val >= thresh + halfK) return val - thresh;
        const d = val - thresh + halfK;
        return (d * d) / (2.0 * knee);
      }

      processBlock(inL, inR, outL, outR, targetAmt, reverbMix) {
        const len = outL.length;
        if (targetAmt <= 0.0005 && this.amtSmooth <= 0.0005 &&
            Math.abs(this.presGrDb) < 0.01 && Math.abs(this.sibGrDb) < 0.01 && Math.abs(this.airGrDb) < 0.01) {
          for (let i = 0; i < len; i++) {
            outL[i] = inL[i];
            outR[i] = inR[i];
          }
          return;
        }

        const refBp = this.refBp, presBp = this.presBp, sibBp = this.sibBp, airHp = this.airHp;
        const presEq = this.presEq, sibEq = this.sibEq, airShelf = this.airShelf;

        for (let i = 0; i < len; i++) {
          this.amtSmooth += this.paramCoef * (targetAmt - this.amtSmooth);
          this.revSmooth += this.paramCoef * ((reverbMix || 0) - this.revSmooth);
          const amt = this.amtSmooth;

          const xL = inL[i];
          const xR = inR[i];

          // Stereo-linked RMS detectors so wide stereo hi-hats & reverb tails trigger equally with center vocals
          const rL = refBp.procL(xL), rR = refBp.procR(xR);
          const pL = presBp.procL(xL), pR = presBp.procR(xR);
          const sL = sibBp.procL(xL), sR = sibBp.procR(xR);
          const aL = airHp.procL(xL), aR = airHp.procR(xR);

          const rE = 0.5 * (rL * rL + rR * rR);
          const pE = 0.5 * (pL * pL + pR * pR);
          const sE = 0.5 * (sL * sL + sR * sR);
          const aE = 0.5 * (aL * aL + aR * aR);

          this.refSq += (rE > this.refSq ? this.refAtk : this.refRel) * (rE - this.refSq);
          this.presSq += (pE > this.presSq ? this.hfAtk : this.hfRel) * (pE - this.presSq);
          this.sibSq += (sE > this.sibSq ? this.hfAtk : this.hfRel) * (sE - this.sibSq);
          this.airSq += (aE > this.airSq ? this.hfAtk : this.hfRel) * (aE - this.airSq);

          this.ctrlCount++;
          if (this.ctrlCount >= this.ctrlStep) {
            this.ctrlCount = 0;

            const refRms = Math.max(Math.sqrt(this.refSq), 0.003);
            const presRms = Math.sqrt(this.presSq);
            const sibRms = Math.sqrt(this.sibSq);
            const airRms = Math.sqrt(this.airSq);

            const refDb = 20.0 * Math.log10(refRms + 1e-7);
            const presAbsDb = 20.0 * Math.log10(presRms + 1e-7);
            const sibAbsDb = 20.0 * Math.log10(sibRms + 1e-7);
            const airAbsDb = 20.0 * Math.log10(airRms + 1e-7);

            const presRelDb = presAbsDb - refDb;
            const sibRelDb = sibAbsDb - refDb;
            const airRelDb = airAbsDb - refDb;

            // Calibrated against pink-noise / modern-master spectral tilt (~-3.5 dB/oct)
            const revShift = 3.2 * this.revSmooth;
            const amtCurve = Math.pow(amt, 0.85);

            const presRelThresh = -6.5 - 7.5 * amtCurve - revShift;
            const sibRelThresh = -11.5 - 8.5 * amtCurve - revShift;
            const airRelThresh = -13.5 - 9.0 * amtCurve - revShift;

            const presAbsThresh = -22.0 - 12.0 * amtCurve - revShift;
            const sibAbsThresh = -26.0 - 12.0 * amtCurve - revShift;
            const airAbsThresh = -28.0 - 12.0 * amtCurve - revShift;

            const presGate = Math.max(0.0, Math.min(1.0, (presAbsDb + 42.0) / 8.0));
            const sibGate = Math.max(0.0, Math.min(1.0, (sibAbsDb + 46.0) / 8.0));
            const airGate = Math.max(0.0, Math.min(1.0, (airAbsDb + 50.0) / 8.0));

            const presEx = Math.max(
              this.softExcess(presRelDb, presRelThresh, 6.0),
              this.softExcess(presAbsDb, presAbsThresh, 6.0) * 0.90
            ) * presGate;
            const sibEx = Math.max(
              this.softExcess(sibRelDb, sibRelThresh, 6.0),
              this.softExcess(sibAbsDb, sibAbsThresh, 6.0) * 0.95
            ) * sibGate;
            const airEx = Math.max(
              this.softExcess(airRelDb, airRelThresh, 6.0),
              this.softExcess(airAbsDb, airAbsThresh, 6.0) * 0.90
            ) * airGate;

            const targetPresGr = -Math.min(6.5 * amt, presEx * (0.42 + 0.34 * amt));
            const targetSibGr = -Math.min(8.5 * amt, sibEx * (0.48 + 0.38 * amt));
            const targetAirGr = -Math.min(4.5 * amt, airEx * (0.34 + 0.28 * amt));

            const stepAtk = 1.0 - Math.pow(1.0 - this.grAtk, this.ctrlStep);
            const stepRel = 1.0 - Math.pow(1.0 - this.grRel, this.ctrlStep);

            this.presGrDb += (targetPresGr < this.presGrDb ? stepAtk : stepRel) * (targetPresGr - this.presGrDb);
            this.sibGrDb += (targetSibGr < this.sibGrDb ? stepAtk : stepRel) * (targetSibGr - this.sibGrDb);
            this.airGrDb += (targetAirGr < this.airGrDb ? stepAtk : stepRel) * (targetAirGr - this.airGrDb);

            presEq.setCoeffs('peaking', 3400.0, 1.20, this.presGrDb, this.sr);
            sibEq.setCoeffs('peaking', 6800.0, 1.15, this.sibGrDb, this.sr);
            airShelf.setCoeffs('highshelf', 10500.0, 0.707, this.airGrDb, this.sr);
          }

          let yL = presEq.procL(xL);
          let yR = presEq.procR(xR);
          yL = sibEq.procL(yL);
          yR = sibEq.procR(yR);
          outL[i] = airShelf.procL(yL);
          outR[i] = airShelf.procR(yR);
        }
      }
    }
  `;

  // --- Pure-JS Soft-Knee Stereo Compressor Core (Exact Offline Parity for Sub Punch & Master Protection) ---
  const SOFT_KNEE_COMP_CORE_SRC = `
    class SoftKneeCompressorCore {
      constructor(sampleRate, thresholdDb, kneeDb, ratio, attackSec, releaseSec) {
        this.sr = sampleRate || 48000;
        this.thresh = thresholdDb;
        this.knee = Math.max(0.0, kneeDb);
        this.ratio = Math.max(1.0, ratio);
        this.atkCoef = Math.exp(-1.0 / Math.max(1.0, attackSec * this.sr));
        this.relCoef = Math.exp(-1.0 / Math.max(1.0, releaseSec * this.sr));
        this.envDb = -96.0;
      }

      processBlock(inL, inR, outL, outR) {
        const len = outL.length;
        const T = this.thresh;
        const W = this.knee;
        const halfW = W * 0.5;
        const slope = 1.0 - (1.0 / this.ratio);
        const aC = this.atkCoef;
        const rC = this.relCoef;

        for (let i = 0; i < len; i++) {
          const xL = inL[i];
          const xR = inR[i];
          const peak = Math.max(Math.abs(xL), Math.abs(xR), 1e-6);
          const inDb = 20.0 * Math.log10(peak);

          if (inDb > this.envDb) {
            this.envDb = aC * this.envDb + (1.0 - aC) * inDb;
          } else {
            this.envDb = rC * this.envDb + (1.0 - rC) * inDb;
          }

          let grDb = 0.0;
          const over = this.envDb - T;
          if (W > 0.01) {
            if (over > -halfW && over < halfW) {
              const d = over + halfW;
              grDb = -slope * (d * d) / (2.0 * W);
            } else if (over >= halfW) {
              grDb = -slope * over;
            }
          } else if (over > 0.0) {
            grDb = -slope * over;
          }

          const g = grDb < -0.001 ? Math.pow(10.0, grDb / 20.0) : 1.0;
          outL[i] = xL * g;
          outR[i] = xR * g;
        }
      }
    }
  `;

  // --- Engine 6: 2x Oversampled 5ms Sliding-Window Lookahead True-Peak Brickwall Limiter ---
  const SOFT_BUS_GUARD_SRC = `
    function softBusGuardSample(x) {
      const ax = x < 0 ? -x : x;
      if (ax <= 1.0) return x;
      const ex = ax - 1.0;
      const clamped = 1.0 + 0.45 * Math.tanh(ex / 0.45);
      return x < 0 ? -clamped : clamped;
    }
  `;

  const LIMITER_CORE_SRC = `
    class LookaheadLimiterCore {
      constructor(sampleRate, ceiling = 0.985) {
        this.sr = sampleRate || 48000;
        this.ceiling = ceiling; // 0.985 before final 0.95 master gain -> <= -0.45 dBTP
        this.lookahead = Math.max(4, Math.round(0.005 * this.sr)); // 5ms exact lookahead
        let size = 64;
        while (size < this.lookahead + 64) size <<= 1;
        this.mask = size - 1;
        this.bufL = new Float32Array(size);
        this.bufR = new Float32Array(size);
        this.wp = 0;

        // O(1) monotonic deque for exact sliding-window peak lookahead
        this.dqVal = new Float32Array(size);
        this.dqIdx = new Float64Array(size);
        this.dqHead = 0;
        this.dqTail = 0;
        this.sampleIdx = 0;

        // 4-point history per channel for 4x Catmull-Rom inter-sample true-peak detection
        this.hL0 = 0; this.hL1 = 0; this.hL2 = 0;
        this.hR0 = 0; this.hR1 = 0; this.hR2 = 0;

        // 2x oversampled anti-aliasing decimator state
        this.oddPrevL = 0;
        this.oddPrevR = 0;
        this.osMix = 0.0;
        this.osRel = 1.0 - Math.exp(-1.0 / (0.012 * this.sr));

        this.gain = 1.0;
        this.atkCoef = Math.exp(-1.0 / Math.max(1.0, 0.0012 * this.sr));
        this.relCoef = Math.exp(-1.0 / Math.max(1.0, 0.060 * this.sr));

        this.volSmooth = 1.0;
        this.volCoef = 1.0 - Math.exp(-1.0 / (0.015 * this.sr));

        this.peakL = 0;
        this.peakR = 0;
        this.minGain = 1.0;
      }

      truePeak4x(y0, y1, y2, y3) {
        let m = Math.max(Math.abs(y1), Math.abs(y2));
        const a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        const a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        const a2 = -0.5 * y0 + 0.5 * y2;
        const p1 = Math.abs(((a0 * 0.25 + a1) * 0.25 + a2) * 0.25 + y1);
        const p2 = Math.abs(((a0 * 0.50 + a1) * 0.50 + a2) * 0.50 + y1);
        const p3 = Math.abs(((a0 * 0.75 + a1) * 0.75 + a2) * 0.75 + y1);
        if (p1 > m) m = p1;
        if (p2 > m) m = p2;
        if (p3 > m) m = p3;
        return m;
      }

      hardBrickwall(x, ceil) {
        if (x > ceil) return ceil;
        if (x < -ceil) return -ceil;
        return x;
      }

      processBlock(inL, inR, outL, outR, targetVolGain, postScale = 1.0) {
        const len = outL.length;
        const mask = this.mask;
        const la = this.lookahead;
        const ceil = this.ceiling;
        const atk = this.atkCoef;
        const rel = this.relCoef;
        const vC = this.volCoef;
        const dqVal = this.dqVal;
        const dqIdx = this.dqIdx;
        const bufL = this.bufL;
        const bufR = this.bufR;

        for (let i = 0; i < len; i++) {
          this.volSmooth += vC * (targetVolGain - this.volSmooth);
          const sL = inL[i] * this.volSmooth;
          const sR = inR[i] * this.volSmooth;

          const tpL = this.truePeak4x(this.hL0, this.hL1, this.hL2, sL);
          const tpR = this.truePeak4x(this.hR0, this.hR1, this.hR2, sR);
          this.hL0 = this.hL1; this.hL1 = this.hL2; this.hL2 = sL;
          this.hR0 = this.hR1; this.hR1 = this.hR2; this.hR2 = sR;
          const curPeak = tpL > tpR ? tpL : tpR;

          const idxNow = this.sampleIdx++;
          while (this.dqHead !== this.dqTail) {
            const prevTail = (this.dqTail - 1) & mask;
            if (dqVal[prevTail] <= curPeak) this.dqTail = prevTail;
            else break;
          }
          dqVal[this.dqTail] = curPeak;
          dqIdx[this.dqTail] = idxNow;
          this.dqTail = (this.dqTail + 1) & mask;

          const minValid = idxNow - la;
          while (this.dqHead !== this.dqTail && dqIdx[this.dqHead] <= minValid) {
            this.dqHead = (this.dqHead + 1) & mask;
          }
          const winPeak = this.dqHead !== this.dqTail ? dqVal[this.dqHead] : curPeak;

          bufL[this.wp] = sL;
          bufR[this.wp] = sR;
          const rp = (this.wp - la) & mask;
          const d0L = bufL[(rp - 1) & mask], d1L = bufL[rp], d2L = bufL[(rp + 1) & mask], d3L = bufL[(rp + 2) & mask];
          const d0R = bufR[(rp - 1) & mask], d1R = bufR[rp], d2R = bufR[(rp + 1) & mask], d3R = bufR[(rp + 2) & mask];
          this.wp = (this.wp + 1) & mask;

          const desiredGain = winPeak > ceil ? (ceil / winPeak) : 1.0;
          if (desiredGain < this.gain) {
            this.gain = atk * this.gain + (1.0 - atk) * desiredGain;
          } else {
            this.gain = rel * this.gain + (1.0 - rel) * desiredGain;
            if (this.gain > 0.99999) this.gain = 1.0;
          }

          // 2x Lagrange half-band midpoint interpolation (zero passband ripple)
          const midL = 0.5625 * (d1L + d2L) - 0.0625 * (d0L + d3L);
          const midR = 0.5625 * (d1R + d2R) - 0.0625 * (d0R + d3R);

          const dPeak = Math.max(Math.abs(d1L), Math.abs(d1R));
          const midPeak = Math.max(Math.abs(midL), Math.abs(midR));
          const appliedGain = (dPeak * this.gain > ceil) ? (ceil / dPeak) : this.gain;
          const midGain = (midPeak * this.gain > ceil) ? (ceil / midPeak) : this.gain;

          const evenL = this.hardBrickwall(d1L * appliedGain, ceil);
          const evenR = this.hardBrickwall(d1R * appliedGain, ceil);
          const oddL = this.hardBrickwall(midL * midGain, ceil);
          const oddR = this.hardBrickwall(midR * midGain, ceil);

          // Anti-aliasing [0.25, 0.5, 0.25] decimator engaged smoothly during nonlinear limiting
          const limitingActive = (appliedGain < 0.998 || midGain < 0.998 || dPeak * this.gain > ceil * 0.96 || midPeak * this.gain > ceil * 0.96);
          if (limitingActive) {
            this.osMix = 1.0;
          } else {
            this.osMix += this.osRel * (0.0 - this.osMix);
          }
          const decL = 0.25 * this.oddPrevL + 0.5 * evenL + 0.25 * oddL;
          const decR = 0.25 * this.oddPrevR + 0.5 * evenR + 0.25 * oddR;
          this.oddPrevL = oddL;
          this.oddPrevR = oddR;

          const oL = this.osMix > 0.001 ? (evenL + (decL - evenL) * this.osMix) : evenL;
          const oR = this.osMix > 0.001 ? (evenR + (decR - evenR) * this.osMix) : evenR;
          outL[i] = oL;
          outR[i] = oR;

          const aL = Math.abs(oL * postScale);
          const aR = Math.abs(oR * postScale);
          if (aL > this.peakL) this.peakL = aL;
          if (aR > this.peakR) this.peakR = aR;
          if (appliedGain < this.minGain) this.minGain = appliedGain;
        }
      }
    }
  `;

  // Instantiate the exact same DSP cores on main thread for Offline Mastering Export
  const BiquadDF2T = new Function(`${BIQUAD_DF2T_SRC}; return BiquadDF2T;`)();
  const InputConditionerCore = new Function(`${INPUT_CONDITIONER_CORE_SRC}; return InputConditionerCore;`)();
  const PhaseLockedStretchCore = new Function(`${PHASE_LOCKED_CORE_SRC}; return PhaseLockedStretchCore;`)();
  const AiryBassAddonCore = new Function(`${AIRY_BASS_CORE_SRC}; return AiryBassAddonCore;`)();
  const VelvetSubSynthCore = new Function(`${VELVET_SUB_SYNTH_CORE_SRC}; return VelvetSubSynthCore;`)();
  const SubMonoMakerCore = new Function(`${SUB_MONO_CORE_SRC}; return SubMonoMakerCore;`)();
  const Dattorro3DLoFiCore = new Function(`${DATTORRO_CORE_SRC}; return Dattorro3DLoFiCore;`)();
  const HighFreqSmoothnessCore = new Function(`${HF_SMOOTHNESS_CORE_SRC}; return HighFreqSmoothnessCore;`)();
  const SoftKneeCompressorCore = new Function(`${SOFT_KNEE_COMP_CORE_SRC}; return SoftKneeCompressorCore;`)();
  const LookaheadLimiterCore = new Function(`${LIMITER_CORE_SRC}; return LookaheadLimiterCore;`)();
  const BS1770LoudnessCore = new Function(`${BS1770_CORE_SRC}; return BS1770LoudnessCore;`)();
  const softBusGuardSample = new Function(`${SOFT_BUS_GUARD_SRC}; return softBusGuardSample;`)();

  // =========================================================================
  // 2. INLINE AUDIOWORKLET BLOB URLS
  // =========================================================================
  const STEM_WORKER_URL = URL.createObjectURL(new Blob([STEM_WORKER_SRC], { type: 'application/javascript' }));

  const CONDITIONER_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${INPUT_CONDITIONER_CORE_SRC}
    class InputConditionerWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'declip', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.coreMain = new InputConditionerCore(sampleRate);
        this.coreVocal = new InputConditionerCore(sampleRate);
        this.splitMode = false;
        this.reportTick = 0;
        this.port.onmessage = (e) => {
          if (e.data && typeof e.data.splitMode === 'boolean') {
            this.splitMode = e.data.splitMode;
          }
        };
      }
      process(inputs, outputs, parameters) {
        const declip = parameters.declip[0];
        const in0 = inputs[0], out0 = outputs[0];
        if (out0 && out0.length >= 2) {
          if (in0 && in0.length > 0) {
            this.coreMain.processBlock(in0[0], in0[1] || in0[0], out0[0], out0[1], declip);
          } else {
            out0[0].fill(0); out0[1].fill(0);
          }
        }
        const in1 = inputs[1], out1 = outputs[1];
        if (out1 && out1.length >= 2) {
          if (this.splitMode && in1 && in1.length > 0) {
            this.coreVocal.processBlock(in1[0], in1[1] || in1[0], out1[0], out1[1], declip);
          } else {
            out1[0].fill(0); out1[1].fill(0);
          }
        }
        if (++this.reportTick >= 40) {
          this.reportTick = 0;
          if (this.coreMain.clipEvents > 0) {
            this.port.postMessage({ clipEvents: this.coreMain.clipEvents });
            this.coreMain.clipEvents = 0;
          }
        }
        return true;
      }
    }
    registerProcessor('input-conditioner', InputConditionerWorklet);
  `], { type: 'application/javascript' }));

  const STRETCH_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${PHASE_LOCKED_CORE_SRC}
    class PhaseLockedStretchWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [
          { name: 'beatGain', defaultValue: 1.0, minValue: 0.0, maxValue: 2.5, automationRate: 'k-rate' },
          { name: 'vocalGain', defaultValue: 1.0, minValue: 0.0, maxValue: 2.5, automationRate: 'k-rate' }
        ];
      }
      constructor() {
        super();
        this.core = new PhaseLockedStretchCore(sampleRate);
        this.vocalCore = new PhaseLockedStretchCore(sampleRate);
        this.dryCore = new PhaseLockedStretchCore(sampleRate);
        this.cores = [this.core, this.vocalCore, this.dryCore];
        this.splitReverb = false;
        this.reportInterval = Math.max(256, Math.round(sampleRate / 30));
        this.reportCount = 0;

        this.port.onmessage = (e) => {
          const d = e.data;
          if (d.type === 'load') {
            this.cores.forEach(c => c.loadBuffers(d.left, d.right));
          } else if (d.type === 'loadStems') {
            this.core.loadStems(d.beatL, d.beatR, d.vocalL, d.vocalR, Boolean(d.immediate));
            this.syncRefs();
          } else if (d.type === 'patchStems') {
            this.core.patchStems(d.origStart, d.beatL, d.beatR, d.vocalL, d.vocalR);
            this.syncRefs();
          } else if (d.type === 'completeStems') {
            this.core.markAllStemsReady();
            this.syncRefs();
          } else if (d.type === 'play') {
            this.cores.forEach(c => {
              if (typeof d.pos === 'number') c.seek(d.pos);
              c.playing = true;
              c.stopping = false;
            });
          } else if (d.type === 'pause') {
            this.cores.forEach(c => { c.stopping = true; });
          } else if (d.type === 'seek') {
            this.cores.forEach(c => c.seek(d.pos));
          } else if (d.type === 'params') {
            if (typeof d.splitReverb === 'boolean') {
              if (this.splitReverb !== d.splitReverb) {
                this.splitReverb = d.splitReverb;
                this.vocalCore.seek(this.core.readPos);
                this.vocalCore.playing = this.core.playing;
                this.vocalCore.fadeGain = this.core.fadeGain;
              }
            }
            this.cores.forEach(c => {
              if (typeof d.speed === 'number') c.speed = d.speed;
              if (typeof d.pitchOn === 'boolean') c.pitchOn = d.pitchOn;
              if (typeof d.pitchSemitones === 'number') c.pitchSemitones = d.pitchSemitones;
              if (typeof d.loop === 'boolean') c.loop = d.loop;
            });
          }
        };
      }

      syncRefs() {
        for (let i = 1; i < this.cores.length; i++) {
          const c = this.cores[i];
          c.beatL = this.core.beatL;
          c.beatR = this.core.beatR;
          c.vocalL = this.core.vocalL;
          c.vocalR = this.core.vocalR;
          c.hasStems = this.core.hasStems;
          c.hasAllStems = this.core.hasAllStems;
          c.stemBlockReady = this.core.stemBlockReady;
        }
      }

      process(inputs, outputs, parameters) {
        const out0 = outputs[0];
        const out1 = outputs[1];
        const out2 = outputs[2];
        if (!out0 || out0.length < 2) return true;
        const bGain = parameters.beatGain[0];
        const vGain = parameters.vocalGain[0];
        const useSplit = this.splitReverb && this.core.hasStems;

        if (useSplit) {
          this.core.targetBeatGain = bGain;
          this.core.targetVocalGain = 0.0;
          this.vocalCore.targetBeatGain = 0.0;
          this.vocalCore.targetVocalGain = vGain;
          this.vocalCore.stemBlend = this.core.stemBlend;
        } else {
          this.core.targetBeatGain = bGain;
          this.core.targetVocalGain = vGain;
        }

        const ended = this.core.renderBlock(out0[0], out0[1]);

        if (out1 && out1.length >= 2) {
          if (useSplit) {
            this.vocalCore.renderBlock(out1[0], out1[1]);
          } else {
            out1[0].fill(0);
            out1[1].fill(0);
          }
        }

        if (out2 && out2.length >= 2) {
          const sameAsMain = !useSplit && (!this.core.hasStems || (Math.abs(bGain - 1.0) < 0.002 && Math.abs(vGain - 1.0) < 0.002));
          if (sameAsMain) {
            out2[0].set(out0[0]);
            out2[1].set(out0[1]);
            this.dryCore.readPos = this.core.readPos;
            this.dryCore.playing = this.core.playing;
            this.dryCore.fadeGain = this.core.fadeGain;
          } else {
            this.dryCore.targetBeatGain = 1.0;
            this.dryCore.targetVocalGain = 1.0;
            this.dryCore.stemBlend = this.core.stemBlend;
            this.dryCore.renderBlock(out2[0], out2[1]);
          }
        }

        this.reportCount += out0[0].length;
        if (ended) {
          this.port.postMessage({ type: 'ended' });
        } else if (this.reportCount >= this.reportInterval) {
          this.reportCount = 0;
          this.port.postMessage({ type: 'pos', pos: this.core.readPos });
        }
        return true;
      }
    }
    registerProcessor('phase-locked-stretch', PhaseLockedStretchWorklet);
  `], { type: 'application/javascript' }));

  const BASS_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${AIRY_BASS_CORE_SRC}
    class AiryBassAddonWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'amount', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.core = new AiryBassAddonCore(sampleRate);
      }
      process(inputs, outputs, parameters) {
        const inp = inputs[0];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!inp || inp.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        const inL = inp[0];
        const inR = inp[1] || inp[0];
        this.core.processBlock(inL, inR, out[0], out[1], parameters.amount[0]);
        return true;
      }
    }
    registerProcessor('airy-bass-addon', AiryBassAddonWorklet);
  `], { type: 'application/javascript' }));

  const VELVET_SUB_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${VELVET_SUB_SYNTH_CORE_SRC}
    class VelvetSubSynthWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'amount', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.core = new VelvetSubSynthCore(sampleRate);
      }
      process(inputs, outputs, parameters) {
        const inp = inputs[0];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!inp || inp.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        const inL = inp[0];
        const inR = inp[1] || inp[0];
        this.core.processBlock(inL, inR, out[0], out[1], parameters.amount[0]);
        return true;
      }
    }
    registerProcessor('velvet-sub-synth', VelvetSubSynthWorklet);
  `], { type: 'application/javascript' }));

  const SUB_MONO_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${SUB_MONO_CORE_SRC}
    class SubMonoMakerWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'mix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.core = new SubMonoMakerCore(sampleRate);
      }
      process(inputs, outputs, parameters) {
        const inp = inputs[0];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!inp || inp.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        this.core.processBlock(inp[0], inp[1] || inp[0], out[0], out[1], parameters.mix[0]);
        return true;
      }
    }
    registerProcessor('sub-mono-maker', SubMonoMakerWorklet);
  `], { type: 'application/javascript' }));

  const REVERB_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${DATTORRO_CORE_SRC}
    class Dattorro3DLoFiWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [
          { name: 'mix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
          { name: 'vocalMix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
          { name: 'beatMix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
          { name: 'ducking', defaultValue: 0.35, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
          { name: 'preDelayMs', defaultValue: 26, minValue: 0, maxValue: 80, automationRate: 'k-rate' }
        ];
      }
      constructor() {
        super();
        this.core = new Dattorro3DLoFiCore(sampleRate);
        this.vocalTank = new Dattorro3DLoFiCore(sampleRate);
        this.splitMode = false;
        this.tmpBL = new Float32Array(256);
        this.tmpBR = new Float32Array(256);
        this.tmpVL = new Float32Array(256);
        this.tmpVR = new Float32Array(256);
        this.port.onmessage = (e) => {
          const d = e.data;
          if (!d) return;
          if (typeof d.profile === 'string') {
            this.core.setProfile(d.profile);
            this.vocalTank.setProfile(d.profile);
          }
          if (typeof d.splitMode === 'boolean') {
            this.splitMode = d.splitMode;
          }
        };
      }
      process(inputs, outputs, parameters) {
        const in0 = inputs[0];
        const in1 = inputs[1];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!in0 || in0.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        const duck = parameters.ducking[0];
        const preMs = parameters.preDelayMs[0];
        const in0L = in0[0], in0R = in0[1] || in0[0];
        const hasVocalBus = this.splitMode && in1 && in1.length >= 2;
        if (!hasVocalBus) {
          this.core.processBlock(in0L, in0R, out[0], out[1], parameters.mix[0], duck, preMs, null, null);
          return true;
        }
        const len = out[0].length;
        const bL = len <= this.tmpBL.length ? this.tmpBL.subarray(0, len) : (this.tmpBL = new Float32Array(len));
        const bR = len <= this.tmpBR.length ? this.tmpBR.subarray(0, len) : (this.tmpBR = new Float32Array(len));
        const vL = len <= this.tmpVL.length ? this.tmpVL.subarray(0, len) : (this.tmpVL = new Float32Array(len));
        const vR = len <= this.tmpVR.length ? this.tmpVR.subarray(0, len) : (this.tmpVR = new Float32Array(len));
        const keyL = in1[0], keyR = in1[1] || in1[0];
        this.core.processBlock(in0L, in0R, bL, bR, parameters.beatMix[0], duck, preMs, keyL, keyR);
        this.vocalTank.processBlock(keyL, keyR, vL, vR, parameters.vocalMix[0], duck, preMs, keyL, keyR);
        for (let i = 0; i < len; i++) {
          out[0][i] = bL[i] + vL[i];
          out[1][i] = bR[i] + vR[i];
        }
        return true;
      }
    }
    registerProcessor('dattorro-3d-lofi-reverb', Dattorro3DLoFiWorklet);
  `], { type: 'application/javascript' }));

  const HF_SMOOTH_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${HF_SMOOTHNESS_CORE_SRC}
    class HighFreqSmoothnessWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [
          { name: 'amount', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' },
          { name: 'reverbMix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }
        ];
      }
      constructor() {
        super();
        this.core = new HighFreqSmoothnessCore(sampleRate);
      }
      process(inputs, outputs, parameters) {
        const inp = inputs[0];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!inp || inp.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        const inL = inp[0];
        const inR = inp[1] || inp[0];
        this.core.processBlock(inL, inR, out[0], out[1], parameters.amount[0], parameters.reverbMix[0]);
        return true;
      }
    }
    registerProcessor('hf-smoothness-processor', HighFreqSmoothnessWorklet);
  `], { type: 'application/javascript' }));

  const LIMITER_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${LIMITER_CORE_SRC}
    ${BS1770_CORE_SRC}
    class LookaheadLimiterWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [
          { name: 'volume', defaultValue: 1.0, minValue: 0.0, maxValue: 2.5, automationRate: 'k-rate' },
          { name: 'abCompare', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }
        ];
      }
      constructor() {
        super();
        this.core = new LookaheadLimiterCore(sampleRate);
        this.procLufs = new BS1770LoudnessCore(sampleRate);
        this.dryLufs = new BS1770LoudnessCore(sampleRate);
        this.procTmpL = new Float32Array(256);
        this.procTmpR = new Float32Array(256);
        this.abMix = 0.0;
        this.abStep = 1.0 / Math.max(1, Math.round(0.015 * sampleRate)); // 15ms click-free crossfade
        this.matchProcGain = 1.0;
        this.matchDryGain = 1.0;
        this.dryPeakEnv = 0.1;
        this.dryPeakRel = 1.0 - Math.exp(-1.0 / (0.350 * sampleRate));
        this.meterInterval = Math.max(256, Math.round(sampleRate / 24));
        this.meterCount = 0;
      }
      process(inputs, outputs, parameters) {
        const inp = inputs[0];
        const dryInp = inputs[1];
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        if (!inp || inp.length === 0) {
          out[0].fill(0); out[1].fill(0);
          return true;
        }
        const len = out[0].length;
        const pL = len <= this.procTmpL.length ? this.procTmpL.subarray(0, len) : (this.procTmpL = new Float32Array(len));
        const pR = len <= this.procTmpR.length ? this.procTmpR.subarray(0, len) : (this.procTmpR = new Float32Array(len));
        const inL = inp[0], inR = inp[1] || inp[0];
        this.core.processBlock(inL, inR, pL, pR, parameters.volume[0], 0.95);

        const abTarget = parameters.abCompare[0] > 0.5 ? 1.0 : 0.0;
        const hasDry = dryInp && dryInp.length > 0;
        const dL = hasDry ? dryInp[0] : pL;
        const dR = hasDry ? (dryInp[1] || dryInp[0]) : pR;

        for (let i = 0; i < len; i++) {
          const outPL = pL[i] * 0.95;
          const outPR = pR[i] * 0.95;
          const rawDL = dL[i];
          const rawDR = dR[i];
          this.procLufs.pushSample(outPL, outPR);
          if (hasDry) {
            this.dryLufs.pushSample(rawDL, rawDR);
            const dPk = Math.max(Math.abs(rawDL), Math.abs(rawDR));
            if (dPk > this.dryPeakEnv) this.dryPeakEnv = dPk;
            else this.dryPeakEnv += this.dryPeakRel * (dPk - this.dryPeakEnv);
          }

          if (this.abMix < abTarget) this.abMix = Math.min(abTarget, this.abMix + this.abStep);
          else if (this.abMix > abTarget) this.abMix = Math.max(abTarget, this.abMix - this.abStep);

          if (this.abMix <= 0.0001 || !hasDry) {
            out[0][i] = pL[i];
            out[1][i] = pR[i];
          } else {
            const pr = this.procLufs.fastRms;
            const dr = this.dryLufs.fastRms;
            let tDry = 1.0;
            let tProc = 1.0;
            if (pr > 1e-4 && dr > 1e-4) {
              const ratio = pr / dr;
              if (ratio > 1.0) {
                tProc = 1.0 / ratio;
              } else {
                tDry = ratio;
              }
            }
            this.matchProcGain += 0.002 * (tProc - this.matchProcGain);
            this.matchDryGain += 0.002 * (tDry - this.matchDryGain);
            // Output pre-final-0.95 equivalent so masterFinalGain (0.95) gives exact matched LUFS
            const mProc = pL[i] * this.matchProcGain;
            const mProcR = pR[i] * this.matchProcGain;
            const mDryL = (rawDL / 0.95) * this.matchDryGain;
            const mDryR = (rawDR / 0.95) * this.matchDryGain;
            out[0][i] = mProc + (mDryL - mProc) * this.abMix;
            out[1][i] = mProcR + (mDryR - mProcR) * this.abMix;
          }
        }

        this.meterCount += len;
        if (this.meterCount >= this.meterInterval) {
          this.meterCount = 0;
          const grDb = this.core.minGain < 0.999 ? 20.0 * Math.log10(this.core.minGain) : 0.0;
          this.port.postMessage({
            peakL: this.core.peakL,
            peakR: this.core.peakR,
            grDb,
            shortTermLufs: this.procLufs.shortTermLufs
          });
          this.core.peakL = 0;
          this.core.peakR = 0;
          this.core.minGain = 1.0;
        }
        return true;
      }
    }
    registerProcessor('lookahead-limiter', LookaheadLimiterWorklet);
  `], { type: 'application/javascript' }));

  // =========================================================================
  // 3. APPLICATION STATE & DOM REFERENCES
  // =========================================================================
  const REVERB_PROFILE_DEFAULTS = { plate: 18, hall: 35, room: 8, lofi: 26 };

  const STUDIO_PRESETS = {
    default: {
      name: 'Default',
      speed: 1.00, reverb: 0, reverbMode: 'combined', reverbVocal: 0, reverbBeat: 0,
      reverbProfile: 'lofi', reverbPreDelay: 26, reverbDucking: 35,
      pitchOn: false, pitchSemitones: 0.0, bass: 0, autoLoudness: false, subMonoOn: false,
      declipOn: false, beatIntensity: 100, vocalIntensity: 100, hfSmooth: 0, volume: 100
    },
    midnight: {
      name: 'Midnight Slowed + Reverb',
      speed: 0.82, reverb: 62, reverbMode: 'split', reverbVocal: 62, reverbBeat: 14,
      reverbProfile: 'hall', reverbPreDelay: 35, reverbDucking: 45,
      pitchOn: false, pitchSemitones: 0.0, bass: 35, autoLoudness: false, subMonoOn: true,
      declipOn: false, beatIntensity: 100, vocalIntensity: 100, hfSmooth: 35, volume: 100
    },
    vocal: {
      name: 'Crystal Vocal Boost',
      speed: 1.00, reverb: 26, reverbMode: 'split', reverbVocal: 26, reverbBeat: 0,
      reverbProfile: 'plate', reverbPreDelay: 20, reverbDucking: 55,
      pitchOn: false, pitchSemitones: 0.0, bass: 0, autoLoudness: false, subMonoOn: false,
      declipOn: false, beatIntensity: 92, vocalIntensity: 135, hfSmooth: 30, volume: 100
    },
    carsub: {
      name: 'Velvet Car Sub',
      speed: 1.00, reverb: 0, reverbMode: 'combined', reverbVocal: 0, reverbBeat: 0,
      reverbProfile: 'lofi', reverbPreDelay: 26, reverbDucking: 35,
      pitchOn: false, pitchSemitones: 0.0, bass: 65, autoLoudness: true, subMonoOn: true,
      declipOn: false, beatIntensity: 112, vocalIntensity: 100, hfSmooth: 22, volume: 100
    },
    restore: {
      name: 'Fix Harsh / Distorted',
      speed: 1.00, reverb: 10, reverbMode: 'combined', reverbVocal: 10, reverbBeat: 10,
      reverbProfile: 'plate', reverbPreDelay: 18, reverbDucking: 50,
      pitchOn: false, pitchSemitones: 0.0, bass: 0, autoLoudness: false, subMonoOn: true,
      declipOn: true, beatIntensity: 100, vocalIntensity: 100, hfSmooth: 65, volume: 100
    },
    acapella: {
      name: 'Pure Acapella',
      speed: 1.00, reverb: 18, reverbMode: 'split', reverbVocal: 18, reverbBeat: 0,
      reverbProfile: 'plate', reverbPreDelay: 18, reverbDucking: 35,
      pitchOn: false, pitchSemitones: 0.0, bass: 0, autoLoudness: false, subMonoOn: false,
      declipOn: false, beatIntensity: 0, vocalIntensity: 100, hfSmooth: 0, volume: 100
    },
    instrumental: {
      name: 'Pure Instrumental',
      speed: 1.00, reverb: 0, reverbMode: 'combined', reverbVocal: 0, reverbBeat: 0,
      reverbProfile: 'lofi', reverbPreDelay: 26, reverbDucking: 35,
      pitchOn: false, pitchSemitones: 0.0, bass: 15, autoLoudness: false, subMonoOn: true,
      declipOn: false, beatIntensity: 100, vocalIntensity: 0, hfSmooth: 0, volume: 100
    }
  };

  const state = {
    ...STUDIO_PRESETS.default,
    activePreset: 'default',
    abCompare: false,
    exportFormat: 'wav16',
    exportStem: 'master',
    exportLufs: 'off',
    loop: true,
    hasTrack: false,
    isPlaying: false,
    trackName: '',
    durationSec: 0,
    currentSample: 0,
    sampleRate: 48000,
    useFallback: false,
  };

  function applyDefaultControls() {
    Object.assign(state, STUDIO_PRESETS.default);
    state.activePreset = 'default';
    state.abCompare = false;
  }

  function clearActivePreset() {
    state.activePreset = null;
  }

  const el = {
    toastContainer: document.getElementById('toast-container'),
    btnChangeHeader: document.getElementById('btn-change-header'),
    btnReset: document.getElementById('btn-reset'),
    btnExport: document.getElementById('btn-export'),
    btnExportOptions: document.getElementById('btn-export-options'),
    exportOptionsPanel: document.getElementById('export-options-panel'),
    exportBtnLabel: document.getElementById('export-btn-label'),
    exportProgress: document.getElementById('export-progress'),
    exportStatus: document.getElementById('export-status'),
    exportPct: document.getElementById('export-pct'),
    exportBar: document.getElementById('export-bar'),

    dropzone: document.getElementById('dropzone'),
    trackBar: document.getElementById('track-bar'),
    fileInput: document.getElementById('file-input'),
    btnBrowse: document.getElementById('btn-browse'),
    btnChangeTrack: document.getElementById('btn-change-track'),
    trackTitle: document.getElementById('track-title'),
    trackMeta: document.getElementById('track-meta'),
    clipBadge: document.getElementById('clip-badge'),
    toggleDeclip: document.getElementById('toggle-declip'),
    valDeclip: document.getElementById('val-declip'),

    specCanvas: document.getElementById('spectrum-canvas'),
    waveCanvas: document.getElementById('waveform-canvas'),
    waveformEmpty: document.getElementById('waveform-empty'),
    waveformDecoding: document.getElementById('waveform-decoding'),
    hoverTime: document.getElementById('hover-time'),

    btnSkipBack: document.getElementById('btn-skip-back'),
    btnPlay: document.getElementById('btn-play'),
    btnSkipFwd: document.getElementById('btn-skip-fwd'),
    iconPlay: document.getElementById('icon-play'),
    iconPause: document.getElementById('icon-pause'),
    timeCurrent: document.getElementById('time-current'),
    timeTotal: document.getElementById('time-total'),
    btnLoop: document.getElementById('btn-loop'),
    btnAbCompare: document.getElementById('btn-ab-compare'),

    meterLufs: document.getElementById('meter-lufs'),
    meterDb: document.getElementById('meter-db'),
    meterGr: document.getElementById('meter-gr'),
    meterL: document.getElementById('meter-l'),
    meterR: document.getElementById('meter-r'),
    meterGrBar: document.getElementById('meter-gr-bar'),

    sliderSpeed: document.getElementById('slider-speed'),
    valSpeed: document.getElementById('val-speed'),
    sliderReverb: document.getElementById('slider-reverb'),
    valReverb: document.getElementById('val-reverb'),
    reverbCombinedWrap: document.getElementById('reverb-combined-wrap'),
    reverbSplitWrap: document.getElementById('reverb-split-wrap'),
    reverbSplitNotice: document.getElementById('reverb-split-notice'),
    sliderReverbVocal: document.getElementById('slider-reverb-vocal'),
    valReverbVocal: document.getElementById('val-reverb-vocal'),
    sliderReverbBeat: document.getElementById('slider-reverb-beat'),
    valReverbBeat: document.getElementById('val-reverb-beat'),
    sliderPredelay: document.getElementById('slider-predelay'),
    valPredelay: document.getElementById('val-predelay'),
    sliderDucking: document.getElementById('slider-ducking'),
    valDucking: document.getElementById('val-ducking'),
    togglePitch: document.getElementById('toggle-pitch'),
    pitchWrap: document.getElementById('pitch-wrap'),
    sliderPitch: document.getElementById('slider-pitch'),
    valPitch: document.getElementById('val-pitch'),
    btnPitchZero: document.getElementById('btn-pitch-zero'),
    sliderBass: document.getElementById('slider-bass'),
    valBass: document.getElementById('val-bass'),
    toggleLoudness: document.getElementById('toggle-loudness'),
    valLoudness: document.getElementById('val-loudness'),
    toggleSubMono: document.getElementById('toggle-sub-mono'),
    valSubMono: document.getElementById('val-sub-mono'),
    sliderBeat: document.getElementById('slider-beat'),
    valBeat: document.getElementById('val-beat'),
    btnBeatReset: document.getElementById('btn-beat-reset'),
    sliderVocal: document.getElementById('slider-vocal'),
    valVocal: document.getElementById('val-vocal'),
    btnVocalReset: document.getElementById('btn-vocal-reset'),
    sliderSmooth: document.getElementById('slider-smooth'),
    valSmooth: document.getElementById('val-smooth'),
    sliderVolume: document.getElementById('slider-volume'),
    valVolume: document.getElementById('val-volume'),
  };

  // Audio Graph Nodes
  let audioCtx = null;
  let decodedBuffer = null;
  let stretchNode = null;
  let conditionerNode = null;
  let bassNode = null; // Preserved AiryBassAddonNode on Main Path
  let velvetSubNode = null;
  let subMonoNode = null;
  let mainHpf24 = null;
  let mainMudEq260 = null;
  let mainAlignDelay = null;
  let subLpf1 = null;
  let subLpf2 = null;
  let subPunchComp = null;
  let subWetGain = null;
  let bassSumBus = null;
  let reverbNode = null;
  let hfSmoothNode = null;
  let masterVolGain = null;
  let busGuardNode = null;
  let dryAlignDelay = null;
  let masterCompNode = null;
  let limiterNode = null;
  let masterFinalGain = null;
  let analyserFFT = null;

  // Neural Stem Separation State (UVR MDX-Net Web Worker)
  let stemWorker = null;
  let isExporting = false;
  const stemState = {
    jobId: 0,
    separating: false,
    liveReady: false,
    ready: false,
    beatL: null,
    beatR: null,
    vocalL: null,
    vocalR: null,
    beatBuffer: null,
    vocalBuffer: null,
    modelName: '',
    provider: '',
    engine: '',
    baseMeta: ''
  };
  let stemWaiters = [];

  // Fallback Nodes (if AudioWorklet is restricted)
  let fbSource = null;
  let fbBeatSource = null;
  let fbVocalSource = null;
  let fbBeatGain = null;
  let fbVocalGain = null;
  let fbStartCtxTime = 0;
  let fbStartOffset = 0;
  let fbSourceBus = null;
  let fbMainHpf24 = null;
  let fbMainMudEq260 = null;
  let fbBassGain = null;
  let fbConvolver = null;
  let fbWetGain = null;
  let fbDryGain = null;
  let fbHfPresEq = null;
  let fbHfSibEq = null;
  let fbVolGain = null;
  let fbCompressor = null;
  let fbFinalGain = null;

  // Visual State
  let waveformPeaks = null;
  let liveMeter = { peakL: 0, peakR: 0, grDb: 0 };
  let isScrubbing = false;

  // =========================================================================
  // 4. UTILITIES & FLETCHER-MUNSON AUTO-LOUDNESS COMPENSATION
  // =========================================================================
  function showToast(msg, isError = false) {
    const div = document.createElement('div');
    div.className = `toast${isError ? ' error' : ''}`;
    div.textContent = msg;
    el.toastContainer.appendChild(div);
    requestAnimationFrame(() => div.classList.add('show'));
    setTimeout(() => {
      div.classList.remove('show');
      setTimeout(() => div.remove(), 240);
    }, 3000);
  }

  function formatTime(sec) {
    if (!isFinite(sec) || sec < 0) return '0:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  }

  function volumeToGain(pct) {
    if (pct <= 0) return 0.0;
    if (pct <= 100) return Math.pow(pct / 100, 1.45);
    return Math.pow(10, (((pct - 100) / 50) * 6.0) / 20);
  }

  // Stem gain mapping: 0% -> exact 0.0 mute, 100% -> exact 1.0 unity (0 dB), 200% -> +6.0 dB boost
  function stemPctToGain(pct) {
    const p = Math.max(0, Math.min(200, Number(pct) || 0));
    if (p <= 0) return 0.0;
    if (p <= 100) return p / 100.0;
    return Math.pow(10, (((p - 100) / 100) * 6.0) / 20);
  }

  // Fletcher-Munson equal-loudness inspired adaptive bass scaling:
  // Adds subtle perceived sub-bass richness at lower listening volumes (<100%)
  // and gently restrains excess sub-bass at high playback levels (>100%).
  function computeEffectiveBassAmount(rawBassPct = state.bass, volPct = state.volume, autoOn = state.autoLoudness) {
    const base = Math.max(0, Math.min(100, rawBassPct)) / 100.0;
    if (!autoOn) return base;
    if (volPct <= 1) return 0.0;

    let eff = base;
    if (volPct < 100) {
      // Smooth psychoacoustic boost curve: up to +28% equivalent richness at low listening levels
      const lowFactor = Math.max(0.0, Math.min(1.0, (100 - Math.max(15, volPct)) / 85.0));
      const contourAdd = 0.28 * Math.pow(lowFactor, 1.15);
      eff = Math.min(1.0, base + contourAdd * (1.0 - 0.35 * base));
    } else if (volPct > 100) {
      // Gently taper excessive sub energy at high listening volumes
      const highFactor = Math.min(1.0, (volPct - 100) / 50.0);
      eff = base * (1.0 - 0.24 * highFactor);
    }
    return Math.max(0.0, Math.min(1.0, eff));
  }

  function createFallbackLoFiIR(ctx) {
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * 3.4);
    const buf = ctx.createBuffer(2, len, sr);
    const L = buf.getChannelData(0);
    const R = buf.getChannelData(1);
    let lpL = 0, lpR = 0;
    const pre = Math.floor(0.026 * sr);
    for (let i = pre; i < len; i++) {
      const t = (i - pre) / sr;
      const env = Math.exp(-t * 1.45) * (1.0 - Math.exp(-t * 28.0));
      lpL += 0.24 * ((Math.random() * 2 - 1) - lpL);
      lpR += 0.24 * ((Math.random() * 2 - 1) - lpR);
      L[i] = lpL * env * 0.55;
      R[i] = lpR * env * 0.55;
    }
    return buf;
  }

  // =========================================================================
  // 5. INITIALIZE AUDIO GRAPH (6-STAGE AUDIOWORKLET + PARALLEL NATIVE WEB AUDIO)
  // =========================================================================
  async function ensureAudioGraph(resumeIfNeeded = false) {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC({ latencyHint: 'interactive' });
      state.sampleRate = audioCtx.sampleRate;
    }
    if (resumeIfNeeded && (audioCtx.state === 'suspended' || audioCtx.state === 'interrupted')) {
      try { await audioCtx.resume(); } catch (_) {}
    } else if (audioCtx.state === 'suspended') {
      try { audioCtx.resume().catch(() => {}); } catch (_) {}
    }
    if (analyserFFT) return;

    analyserFFT = audioCtx.createAnalyser();
    analyserFFT.fftSize = 2048;
    analyserFFT.smoothingTimeConstant = 0.70;
    analyserFFT.minDecibels = -85;
    analyserFFT.maxDecibels = -8;

    try {
      if (!audioCtx.audioWorklet) throw new Error('AudioWorklet unavailable');
      await Promise.all([
        audioCtx.audioWorklet.addModule(CONDITIONER_WORKLET_URL),
        audioCtx.audioWorklet.addModule(STRETCH_WORKLET_URL),
        audioCtx.audioWorklet.addModule(BASS_WORKLET_URL),
        audioCtx.audioWorklet.addModule(VELVET_SUB_WORKLET_URL),
        audioCtx.audioWorklet.addModule(SUB_MONO_WORKLET_URL),
        audioCtx.audioWorklet.addModule(REVERB_WORKLET_URL),
        audioCtx.audioWorklet.addModule(HF_SMOOTH_WORKLET_URL),
        audioCtx.audioWorklet.addModule(LIMITER_WORKLET_URL),
      ]);

      // Stage 1: Phase-Locked Stretch & Pitch (Out 0: Main/Beat, Out 1: Vocal Split, Out 2: Dry Reference)
      stretchNode = new AudioWorkletNode(audioCtx, 'phase-locked-stretch', {
        numberOfInputs: 0,
        numberOfOutputs: 3,
        outputChannelCount: [2, 2, 2]
      });
      stretchNode.port.onmessage = (e) => {
        const d = e.data;
        if (d.type === 'pos' && !isScrubbing) {
          state.currentSample = d.pos;
          saveTabUiState(false);
        } else if (d.type === 'ended') {
          state.isPlaying = false;
          state.currentSample = 0;
          saveTabUiState(true);
          updatePlayUI();
        }
      };

      // Stage 0: Input Conditioning, -6 dB Internal Headroom & Real-Time Cubic Hermite De-Clipper
      conditionerNode = new AudioWorkletNode(audioCtx, 'input-conditioner', {
        numberOfInputs: 2,
        numberOfOutputs: 2,
        outputChannelCount: [2, 2]
      });
      conditionerNode.port.onmessage = (e) => {
        if (e.data && e.data.clipEvents > 0 && el.clipBadge) {
          el.clipBadge.hidden = false;
        }
      };

      // Stage 2: Upgraded Parallel Velvet Sub-Bass System (Main Path + Sub-Processing Path)
      mainHpf24 = audioCtx.createBiquadFilter();
      mainHpf24.type = 'highpass';
      mainHpf24.frequency.value = 24.0;
      mainHpf24.Q.value = 0.707;

      mainMudEq260 = audioCtx.createBiquadFilter();
      mainMudEq260.type = 'peaking';
      mainMudEq260.frequency.value = 260.0;
      mainMudEq260.Q.value = 1.4;
      mainMudEq260.gain.value = 0.0;

      bassNode = new AudioWorkletNode(audioCtx, 'airy-bass-addon', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      mainAlignDelay = audioCtx.createDelay(0.05);
      mainAlignDelay.delayTime.value = 0.006;

      subLpf1 = audioCtx.createBiquadFilter();
      subLpf1.type = 'lowpass';
      subLpf1.frequency.value = 95.0;
      subLpf1.Q.value = 0.707;

      subLpf2 = audioCtx.createBiquadFilter();
      subLpf2.type = 'lowpass';
      subLpf2.frequency.value = 95.0;
      subLpf2.Q.value = 0.707;

      velvetSubNode = new AudioWorkletNode(audioCtx, 'velvet-sub-synth', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      subPunchComp = audioCtx.createDynamicsCompressor();
      subPunchComp.threshold.value = -24.0;
      subPunchComp.knee.value = 12.0;
      subPunchComp.ratio.value = 4.0;
      subPunchComp.attack.value = 0.015;
      subPunchComp.release.value = 0.08;

      subWetGain = audioCtx.createGain();
      subWetGain.gain.value = 0.0;

      bassSumBus = audioCtx.createGain();
      bassSumBus.gain.value = 1.0;

      // Stage 2B: Brainworx-style Side-Only LR4 110 Hz Sub-Bass Mono Maker
      subMonoNode = new AudioWorkletNode(audioCtx, 'sub-mono-maker', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      // Stage 3: Flagship Hybrid Spatial Reverb (Combined + Split Beat/Vocal, 4 Profiles, Ducking, Pre-Delay)
      reverbNode = new AudioWorkletNode(audioCtx, 'dattorro-3d-lofi-reverb', {
        numberOfInputs: 2,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      // Stage 4: Adaptive High-Frequency Smoothness (post-reverb)
      hfSmoothNode = new AudioWorkletNode(audioCtx, 'hf-smoothness-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      // Stage 5: Headroom Restore (*2.0) + Track Volume -> Soft Bus Saturation Guard -> 20:1 Comp -> 2x Limiter + A/B
      masterVolGain = audioCtx.createGain();
      masterVolGain.gain.value = 2.0;

      busGuardNode = audioCtx.createWaveShaper();
      const curveLen = 8193;
      const guardCurve = new Float32Array(curveLen);
      for (let i = 0; i < curveLen; i++) {
        const x = ((i / (curveLen - 1)) * 2.0 - 1.0) * 4.0; // maps [-4, +4] -> scaled cleanly on WaveShaper
        guardCurve[i] = softBusGuardSample(x);
      }
      // Note: WaveShaper maps [-1, +1] input domain; wrap with 0.25 pre-scale / keep direct domain [-1..1] by mapping [-4..+4]:
      // Simpler exact [-1..1] WaveShaper: instead apply exact identity for [-1..1] using pre/post 0.25x & Wait - WaveShaper clamps outside [-1,1]!
      // To get > 1.0 soft saturation on native WaveShaper without scaling loss: preGain(0.25) -> WaveShaper(guardCurve[-4..+4])!
      const busGuardPre = audioCtx.createGain();
      busGuardPre.gain.value = 0.25;
      busGuardNode.curve = guardCurve;
      busGuardNode.oversample = '2x';

      masterCompNode = audioCtx.createDynamicsCompressor();
      masterCompNode.threshold.value = -1.5;
      masterCompNode.knee.value = 0.0;
      masterCompNode.ratio.value = 20.0;
      masterCompNode.attack.value = 0.001;
      masterCompNode.release.value = 0.05;

      dryAlignDelay = audioCtx.createDelay(0.05);
      dryAlignDelay.delayTime.value = (48 / audioCtx.sampleRate) + 0.006;

      limiterNode = new AudioWorkletNode(audioCtx, 'lookahead-limiter', {
        numberOfInputs: 2,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });
      limiterNode.port.onmessage = (e) => { liveMeter = e.data; };

      masterFinalGain = audioCtx.createGain();
      masterFinalGain.gain.value = 0.95;

      // Wire Full Flagship Dual-Bus DSP Pipeline
      stretchNode.connect(conditionerNode, 0, 0);
      stretchNode.connect(conditionerNode, 1, 1);
      stretchNode.connect(dryAlignDelay, 2, 0);
      dryAlignDelay.connect(limiterNode, 0, 1);

      conditionerNode.connect(mainHpf24, 0, 0);
      mainHpf24.connect(mainMudEq260);
      mainMudEq260.connect(bassNode);
      bassNode.connect(mainAlignDelay);
      mainAlignDelay.connect(bassSumBus);

      conditionerNode.connect(subLpf1, 0, 0);
      subLpf1.connect(subLpf2);
      subLpf2.connect(velvetSubNode);
      velvetSubNode.connect(subPunchComp);
      subPunchComp.connect(subWetGain);
      subWetGain.connect(bassSumBus);

      bassSumBus.connect(subMonoNode);
      subMonoNode.connect(reverbNode, 0, 0);
      conditionerNode.connect(reverbNode, 1, 1);

      reverbNode.connect(hfSmoothNode);
      hfSmoothNode.connect(masterVolGain);
      masterVolGain.connect(busGuardPre);
      busGuardPre.connect(busGuardNode);
      busGuardNode.connect(masterCompNode);
      masterCompNode.connect(limiterNode, 0, 0);
      limiterNode.connect(masterFinalGain);
      masterFinalGain.connect(analyserFFT);
      analyserFFT.connect(audioCtx.destination);

      state.useFallback = false;
    } catch (err) {
      console.warn('AudioWorklet unavailable, using compatibility Web Audio graph:', err);
      state.useFallback = true;

      fbSourceBus = audioCtx.createGain();
      fbBeatGain = audioCtx.createGain();
      fbBeatGain.gain.value = 1.0;
      fbVocalGain = audioCtx.createGain();
      fbVocalGain.gain.value = 1.0;
      fbBeatGain.connect(fbSourceBus);
      fbVocalGain.connect(fbSourceBus);
      const fbSumBus = audioCtx.createGain();

      // Main Path (24 Hz HPF + 260 Hz Mud EQ + 6ms delay alignment)
      fbMainHpf24 = audioCtx.createBiquadFilter();
      fbMainHpf24.type = 'highpass'; fbMainHpf24.frequency.value = 24; fbMainHpf24.Q.value = 0.707;
      fbMainMudEq260 = audioCtx.createBiquadFilter();
      fbMainMudEq260.type = 'peaking'; fbMainMudEq260.frequency.value = 260; fbMainMudEq260.Q.value = 1.4; fbMainMudEq260.gain.value = 0;
      const fbAlign = audioCtx.createDelay(0.05); fbAlign.delayTime.value = 0.006;

      // Sub Path (2x 95 Hz LPF Q=0.707 + Punch Compressor + Wet Gain)
      const lp1 = audioCtx.createBiquadFilter(); lp1.type = 'lowpass'; lp1.frequency.value = 95; lp1.Q.value = 0.707;
      const lp2 = audioCtx.createBiquadFilter(); lp2.type = 'lowpass'; lp2.frequency.value = 95; lp2.Q.value = 0.707;
      const fbSubComp = audioCtx.createDynamicsCompressor();
      fbSubComp.threshold.value = -24; fbSubComp.knee.value = 12; fbSubComp.ratio.value = 4; fbSubComp.attack.value = 0.015; fbSubComp.release.value = 0.08;
      fbBassGain = audioCtx.createGain(); fbBassGain.gain.value = 0;

      fbSourceBus.connect(fbMainHpf24); fbMainHpf24.connect(fbMainMudEq260); fbMainMudEq260.connect(fbAlign); fbAlign.connect(fbSumBus);
      fbSourceBus.connect(lp1); lp1.connect(lp2); lp2.connect(fbSubComp); fbSubComp.connect(fbBassGain); fbBassGain.connect(fbSumBus);

      fbDryGain = audioCtx.createGain();
      fbWetGain = audioCtx.createGain();
      fbConvolver = audioCtx.createConvolver();
      fbConvolver.buffer = createFallbackLoFiIR(audioCtx);

      fbHfPresEq = audioCtx.createBiquadFilter();
      fbHfPresEq.type = 'peaking'; fbHfPresEq.frequency.value = 3400; fbHfPresEq.Q.value = 1.20; fbHfPresEq.gain.value = 0;
      fbHfSibEq = audioCtx.createBiquadFilter();
      fbHfSibEq.type = 'peaking'; fbHfSibEq.frequency.value = 6800; fbHfSibEq.Q.value = 1.15; fbHfSibEq.gain.value = 0;

      fbVolGain = audioCtx.createGain();
      fbCompressor = audioCtx.createDynamicsCompressor();
      fbCompressor.threshold.value = -1.5;
      fbCompressor.knee.value = 0;
      fbCompressor.ratio.value = 20;
      fbCompressor.attack.value = 0.001;
      fbCompressor.release.value = 0.05;

      fbFinalGain = audioCtx.createGain();
      fbFinalGain.gain.value = 0.95;

      fbSumBus.connect(fbDryGain);
      fbSumBus.connect(fbConvolver);
      fbConvolver.connect(fbWetGain);
      fbDryGain.connect(fbHfPresEq);
      fbWetGain.connect(fbHfPresEq);
      fbHfPresEq.connect(fbHfSibEq);
      fbHfSibEq.connect(fbVolGain);
      fbVolGain.connect(fbCompressor);
      fbCompressor.connect(fbFinalGain);
      fbFinalGain.connect(analyserFFT);
      analyserFFT.connect(audioCtx.destination);
    }

    applyDSP(true);
  }

  // =========================================================================
  // 5B. TAB-SCOPED SAVE STATE (SURVIVES SCREEN LOCK / RELOAD, RESETS ON CLOSE)
  // =========================================================================
  const SESSION_ID_KEY = 'ial_tab_session_id';
  const SESSION_UI_KEY = 'ial_tab_ui_state';
  const STATE_DB_NAME = 'infinite-audio-labs-state';
  const STATE_STORE = 'sessions';
  let activeTabSessionId = null;
  let lastUiSaveAt = 0;
  let lockHeldForId = null;

  function openStateDb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') return reject(new Error('No IndexedDB'));
      const req = indexedDB.open(STATE_DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STATE_STORE)) {
          db.createObjectStore(STATE_STORE, { keyPath: 'sessionId' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  function holdSessionLock(sessionId) {
    if (!sessionId || lockHeldForId === sessionId) return;
    lockHeldForId = sessionId;
    try {
      if (typeof navigator !== 'undefined' && navigator.locks && navigator.locks.request) {
        navigator.locks.request(`ial_lock_${sessionId}`, () => new Promise(() => {}));
      }
    } catch (_) {}
  }

  function ensureTabSessionId() {
    if (activeTabSessionId) return activeTabSessionId;
    try {
      let existing = sessionStorage.getItem(SESSION_ID_KEY);
      if (!existing) {
        existing = `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
        sessionStorage.setItem(SESSION_ID_KEY, existing);
      }
      activeTabSessionId = existing;
      holdSessionLock(existing);
    } catch (_) {}
    return activeTabSessionId;
  }

  function saveTabUiState(force = true) {
    const now = performance.now();
    if (!force && (now - lastUiSaveAt) < 900) return;
    lastUiSaveAt = now;
    try {
      if (!activeTabSessionId && !state.hasTrack) return;
      const sid = ensureTabSessionId();
      if (!sid) return;
      sessionStorage.setItem(SESSION_UI_KEY, JSON.stringify({
        hasTrack: state.hasTrack,
        trackName: state.trackName,
        currentSample: Math.max(0, Math.floor(state.currentSample || 0)),
        activePreset: state.activePreset,
        speed: state.speed,
        reverb: state.reverb,
        reverbMode: state.reverbMode,
        reverbVocal: state.reverbVocal,
        reverbBeat: state.reverbBeat,
        reverbProfile: state.reverbProfile,
        reverbPreDelay: state.reverbPreDelay,
        reverbDucking: state.reverbDucking,
        pitchOn: state.pitchOn,
        pitchSemitones: state.pitchSemitones,
        bass: state.bass,
        autoLoudness: state.autoLoudness,
        subMonoOn: state.subMonoOn,
        declipOn: state.declipOn,
        beatIntensity: state.beatIntensity,
        vocalIntensity: state.vocalIntensity,
        hfSmooth: state.hfSmooth,
        volume: state.volume,
        loop: state.loop
      }));
    } catch (_) {}
  }

  async function saveUploadedFileToStateDb(fileName, mimeType, arrayBuffer) {
    try {
      const sid = ensureTabSessionId();
      if (!sid || !arrayBuffer) return;
      const db = await openStateDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STATE_STORE, 'readwrite');
        tx.objectStore(STATE_STORE).put({
          sessionId: sid,
          fileName,
          mimeType: mimeType || 'audio/*',
          fileBuffer: arrayBuffer,
          stemsReady: false,
          vocalL: null,
          vocalR: null,
          modelName: '',
          provider: '',
          engine: '',
          updatedAt: Date.now()
        });
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch (_) {}
  }

  async function saveSeparatedStemsToStateDb(vocalL, vocalR, modelName, provider, engine) {
    try {
      if (!activeTabSessionId || !vocalL || !vocalR) return;
      // Keep mobile Safari/Chrome IndexedDB footprint safe (skip oversized >120MB raw stems; raw file still reloads & separates)
      if ((vocalL.byteLength + vocalR.byteLength) > 120 * 1024 * 1024) return;
      const db = await openStateDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STATE_STORE, 'readwrite');
        const store = tx.objectStore(STATE_STORE);
        const getReq = store.get(activeTabSessionId);
        getReq.onsuccess = () => {
          const rec = getReq.result;
          if (!rec) return;
          rec.stemsReady = true;
          rec.vocalL = vocalL;
          rec.vocalR = vocalR;
          rec.modelName = modelName || '';
          rec.provider = provider || '';
          rec.engine = engine || '';
          rec.updatedAt = Date.now();
          store.put(rec);
        };
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
    } catch (_) {}
  }

  async function loadSessionRecordFromStateDb(sid) {
    try {
      const db = await openStateDb();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STATE_STORE, 'readonly');
        const req = tx.objectStore(STATE_STORE).get(sid);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error);
      });
    } catch (_) {
      return null;
    }
  }

  async function cleanupClosedTabSessions() {
    try {
      const db = await openStateDb();
      const keys = await new Promise((resolve, reject) => {
        const tx = db.transaction(STATE_STORE, 'readonly');
        const req = tx.objectStore(STATE_STORE).getAllKeys();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        let isClosed = true;
        if (typeof navigator !== 'undefined' && navigator.locks && navigator.locks.request) {
          isClosed = await navigator.locks.request(`ial_lock_${k}`, { ifAvailable: true }, (lock) => Boolean(lock));
        }
        if (isClosed) {
          await new Promise((resolve) => {
            const tx = db.transaction(STATE_STORE, 'readwrite');
            tx.objectStore(STATE_STORE).delete(k);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          });
        }
      }
    } catch (_) {}
  }

  async function restoreTabSessionIfActive() {
    let savedId = null;
    let savedUi = null;
    try {
      savedId = sessionStorage.getItem(SESSION_ID_KEY);
      const rawUi = sessionStorage.getItem(SESSION_UI_KEY);
      if (rawUi) savedUi = JSON.parse(rawUi);
    } catch (_) {}

    if (!savedId) {
      cleanupClosedTabSessions();
      return;
    }

    activeTabSessionId = savedId;
    holdSessionLock(savedId);

    if (savedUi && typeof savedUi === 'object') {
      state.activePreset = typeof savedUi.activePreset === 'string' ? savedUi.activePreset : null;
      if (typeof savedUi.speed === 'number') state.speed = savedUi.speed;
      if (typeof savedUi.reverb === 'number') state.reverb = savedUi.reverb;
      if (typeof savedUi.reverbMode === 'string') state.reverbMode = savedUi.reverbMode;
      if (typeof savedUi.reverbVocal === 'number') state.reverbVocal = savedUi.reverbVocal;
      if (typeof savedUi.reverbBeat === 'number') state.reverbBeat = savedUi.reverbBeat;
      if (typeof savedUi.reverbProfile === 'string') state.reverbProfile = savedUi.reverbProfile;
      if (typeof savedUi.reverbPreDelay === 'number') state.reverbPreDelay = savedUi.reverbPreDelay;
      if (typeof savedUi.reverbDucking === 'number') state.reverbDucking = savedUi.reverbDucking;
      if (typeof savedUi.pitchOn === 'boolean') state.pitchOn = savedUi.pitchOn;
      if (typeof savedUi.pitchSemitones === 'number') state.pitchSemitones = savedUi.pitchSemitones;
      if (typeof savedUi.bass === 'number') state.bass = savedUi.bass;
      if (typeof savedUi.autoLoudness === 'boolean') state.autoLoudness = savedUi.autoLoudness;
      if (typeof savedUi.subMonoOn === 'boolean') state.subMonoOn = savedUi.subMonoOn;
      if (typeof savedUi.declipOn === 'boolean') state.declipOn = savedUi.declipOn;
      if (typeof savedUi.beatIntensity === 'number') state.beatIntensity = savedUi.beatIntensity;
      if (typeof savedUi.vocalIntensity === 'number') state.vocalIntensity = savedUi.vocalIntensity;
      if (typeof savedUi.hfSmooth === 'number') state.hfSmooth = savedUi.hfSmooth;
      if (typeof savedUi.volume === 'number') state.volume = savedUi.volume;
      if (typeof savedUi.loop === 'boolean') state.loop = savedUi.loop;
      syncUI();
    }

    if (!savedUi || !savedUi.hasTrack) return;

    try {
      const rec = await loadSessionRecordFromStateDb(savedId);
      if (!rec || !rec.fileBuffer || window.__ialUserReplacedTrack) return;

      el.waveformEmpty.classList.add('hidden');
      el.waveformDecoding.classList.remove('hidden');

      await ensureAudioGraph(false);
      const decoded = await audioCtx.decodeAudioData(rec.fileBuffer.slice(0));
      if (window.__ialUserReplacedTrack) return;

      const preserveSample = Math.max(0, Math.min(decoded.length - 1, Number(savedUi.currentSample) || 0));
      const hasCachedStems = Boolean(
        rec.stemsReady && rec.vocalL && rec.vocalR && rec.vocalL.length === decoded.length && rec.vocalR.length === decoded.length
      );
      await loadBufferIntoStudio(decoded, rec.fileName || savedUi.trackName || 'track', {
        preserveSample,
        skipSeparation: hasCachedStems
      });

      if (hasCachedStems && !window.__ialUserReplacedTrack) {
        const origL = decoded.getChannelData(0);
        const origR = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : origL;
        const len = decoded.length;
        const vocalL = rec.vocalL instanceof Float32Array ? rec.vocalL : new Float32Array(rec.vocalL);
        const vocalR = rec.vocalR instanceof Float32Array ? rec.vocalR : new Float32Array(rec.vocalR);
        const beatL = new Float32Array(len);
        const beatR = new Float32Array(len);
        for (let i = 0; i < len; i++) {
          beatL[i] = origL[i] - vocalL[i];
          beatR[i] = origR[i] - vocalR[i];
        }
        stemState.separating = false;
        stemState.liveReady = true;
        stemState.ready = true;
        stemState.beatL = beatL;
        stemState.beatR = beatR;
        stemState.vocalL = vocalL;
        stemState.vocalR = vocalR;
        stemState.modelName = rec.modelName || 'UVR-MDX-NET-Voc_FT';
        stemState.provider = rec.provider || 'Restored';
        stemState.engine = rec.engine || '';

        if (audioCtx && state.useFallback) {
          const bBuf = audioCtx.createBuffer(2, len, decoded.sampleRate);
          bBuf.copyToChannel(beatL, 0);
          bBuf.copyToChannel(beatR, 1);
          const vBuf = audioCtx.createBuffer(2, len, decoded.sampleRate);
          vBuf.copyToChannel(vocalL, 0);
          vBuf.copyToChannel(vocalR, 1);
          stemState.beatBuffer = bBuf;
          stemState.vocalBuffer = vBuf;
        }

        if (stretchNode) {
          const bLC = new Float32Array(beatL);
          const bRC = new Float32Array(beatR);
          const vLC = new Float32Array(vocalL);
          const vRC = new Float32Array(vocalR);
          stretchNode.port.postMessage(
            { type: 'loadStems', beatL: bLC, beatR: bRC, vocalL: vLC, vocalR: vRC, immediate: true },
            [bLC.buffer, bRC.buffer, vLC.buffer, vRC.buffer]
          );
          if (preserveSample > 0) {
            stretchNode.port.postMessage({ type: 'seek', pos: preserveSample });
          }
        }
        el.trackMeta.textContent = `${stemState.baseMeta} · Neural Stems Ready (${stemState.provider})`;
        applyDSP(true);
      }
    } catch (err) {
      console.warn('[SessionPersistence] Could not restore session:', err);
      el.waveformDecoding.classList.add('hidden');
      if (!state.hasTrack) el.waveformEmpty.classList.remove('hidden');
    }
  }

  // =========================================================================
  // 6. REAL-TIME DSP UPDATES & EXPOSED SMOOTH BASS CONTROL (0..100)
  // =========================================================================
  function applyBassDSP(immediate = false) {
    if (!audioCtx || !analyserFFT) return;
    const now = audioCtx.currentTime;
    const tc = immediate ? 0.002 : 0.030; // 30 ms click-free smoothing time constant
    const effBass = computeEffectiveBassAmount(state.bass, state.volume, state.autoLoudness);
    const mudCutDb = -2.5 * effBass;
    const subDriveGain = 1.25 * Math.pow(effBass, 0.88);

    if (bassNode && velvetSubNode && subWetGain && mainMudEq260) {
      bassNode.parameters.get('amount').setTargetAtTime(effBass, now, tc);
      velvetSubNode.parameters.get('amount').setTargetAtTime(effBass, now, tc);
      subWetGain.gain.setTargetAtTime(subDriveGain, now, tc);
      mainMudEq260.gain.setTargetAtTime(mudCutDb, now, tc);
    } else if (fbBassGain && fbMainMudEq260) {
      fbBassGain.gain.setTargetAtTime(1.55 * Math.pow(effBass, 0.88), now, tc);
      fbMainMudEq260.gain.setTargetAtTime(mudCutDb, now, tc);
    }
    if (subMonoNode) {
      subMonoNode.parameters.get('mix').setTargetAtTime(state.subMonoOn ? 1.0 : 0.0, now, tc);
    }
  }

  // Smooth public API for Bass Boost (0 to 100) using setTargetAtTime(..., 0.03)
  function setBassBoost(amount) {
    const clamped = Math.max(0, Math.min(100, Number(amount) || 0));
    state.bass = Math.round(clamped);
    clearActivePreset();
    if (el.sliderBass) {
      el.sliderBass.value = state.bass;
      el.sliderBass.style.setProperty('--val-p', (state.bass / 100).toFixed(6));
    }
    if (el.valBass) {
      el.valBass.textContent = `+${state.bass}%`;
    }
    document.querySelectorAll('.preset-pill').forEach(btn => btn.classList.remove('active'));
    applyBassDSP(false);
    saveTabUiState(true);
  }

  function applyPreset(presetId) {
    const p = STUDIO_PRESETS[presetId];
    if (!p) return;
    Object.assign(state, p);
    state.activePreset = presetId;
    syncUI();
  }

  function applyDSP(immediate = false) {
    if (!audioCtx || !analyserFFT) return;
    const now = audioCtx.currentTime;
    const tc = immediate ? 0.002 : 0.030;

    const splitActive = state.reverbMode === 'split' && stemState.ready;
    if (conditionerNode) {
      conditionerNode.parameters.get('declip').setTargetAtTime(state.declipOn ? 1.0 : 0.0, now, tc);
      conditionerNode.port.postMessage({ splitMode: splitActive });
    }

    // 1. Speed, Pitch & Sample-Locked Beat/Vocal Stem Gains
    const beatGain = stemPctToGain(state.beatIntensity);
    const vocalGain = stemPctToGain(state.vocalIntensity);
    if (stretchNode) {
      stretchNode.port.postMessage({
        type: 'params',
        speed: state.speed,
        pitchOn: state.pitchOn,
        pitchSemitones: state.pitchSemitones,
        loop: state.loop,
        splitReverb: splitActive
      });
      stretchNode.parameters.get('beatGain').setTargetAtTime(beatGain, now, tc);
      stretchNode.parameters.get('vocalGain').setTargetAtTime(vocalGain, now, tc);
    } else {
      if (fbSource) fbSource.playbackRate.setTargetAtTime(state.speed, now, tc);
      if (fbBeatSource) fbBeatSource.playbackRate.setTargetAtTime(state.speed, now, tc);
      if (fbVocalSource) fbVocalSource.playbackRate.setTargetAtTime(state.speed, now, tc);
      if (fbBeatGain && fbVocalGain) {
        fbBeatGain.gain.setTargetAtTime(beatGain, now, tc);
        fbVocalGain.gain.setTargetAtTime(vocalGain, now, tc);
      }
    }

    // 3. Upgraded Velvet Sub-Bass + Main Path Mud Cut + Auto-Loudness + Sub-Mono Maker
    applyBassDSP(immediate);

    // 4. Flagship Hybrid Spatial Reverb (Combined vs Split Vocal/Beat, 4 Profiles, Pre-Delay, Ducking)
    const mix = (splitActive ? Math.max(state.reverbVocal, state.reverbBeat) : state.reverb) / 100.0;
    const vMix = state.reverbVocal / 100.0;
    const bMix = state.reverbBeat / 100.0;
    const duckAmt = state.reverbDucking / 100.0;
    if (reverbNode) {
      reverbNode.port.postMessage({ profile: state.reverbProfile, splitMode: splitActive });
      reverbNode.parameters.get('mix').setTargetAtTime(state.reverb / 100.0, now, tc);
      reverbNode.parameters.get('vocalMix').setTargetAtTime(vMix, now, tc);
      reverbNode.parameters.get('beatMix').setTargetAtTime(bMix, now, tc);
      reverbNode.parameters.get('ducking').setTargetAtTime(duckAmt, now, tc);
      reverbNode.parameters.get('preDelayMs').setTargetAtTime(state.reverbPreDelay, now, tc);
    } else if (fbWetGain && fbDryGain) {
      fbWetGain.gain.setTargetAtTime(Math.pow(mix, 0.82) * 1.1, now, tc);
      fbDryGain.gain.setTargetAtTime(1.0 - 0.35 * mix * mix, now, tc);
    }

    // 5. Adaptive High-Frequency Smoothness (reverb-aware)
    const smoothAmt = state.hfSmooth / 100.0;
    if (hfSmoothNode) {
      hfSmoothNode.parameters.get('amount').setTargetAtTime(smoothAmt, now, tc);
      hfSmoothNode.parameters.get('reverbMix').setTargetAtTime(mix, now, tc);
    } else if (fbHfPresEq && fbHfSibEq) {
      fbHfPresEq.gain.setTargetAtTime(-4.5 * smoothAmt, now, tc);
      fbHfSibEq.gain.setTargetAtTime(-6.0 * smoothAmt, now, tc);
    }

    // 6. Headroom Restore (*2.0) + Track Volume -> Soft Guard -> Master Compressor -> 2x Limiter & A/B
    const volGain = volumeToGain(state.volume);
    if (masterVolGain && limiterNode) {
      masterVolGain.gain.setTargetAtTime(volGain * 2.0, now, tc);
      limiterNode.parameters.get('volume').setTargetAtTime(1.0, now, tc);
      limiterNode.parameters.get('abCompare').setTargetAtTime(state.abCompare ? 1.0 : 0.0, now, 0.002);
    } else if (fbVolGain) {
      fbVolGain.gain.setTargetAtTime(volGain, now, tc);
    }
  }

  // Expose controlled DSP API for external integration / testing
  window.InfiniteAudioLabs = {
    setBassBoost,
    setAutoLoudness(enabled) {
      state.autoLoudness = Boolean(enabled);
      clearActivePreset();
      syncUI();
    },
    setSubMono(enabled) {
      state.subMonoOn = Boolean(enabled);
      clearActivePreset();
      syncUI();
    },
    setDeclip(enabled) {
      state.declipOn = Boolean(enabled);
      clearActivePreset();
      syncUI();
    },
    setBeatIntensity(pct) {
      state.beatIntensity = Math.max(0, Math.min(200, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setVocalIntensity(pct) {
      state.vocalIntensity = Math.max(0, Math.min(200, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setHighFreqSmoothness(pct) {
      state.hfSmooth = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setReverbMode(mode) {
      state.reverbMode = mode === 'split' ? 'split' : 'combined';
      clearActivePreset();
      syncUI();
    },
    setReverbProfile(profile) {
      if (REVERB_PROFILE_DEFAULTS[profile] !== undefined) {
        state.reverbProfile = profile;
        state.reverbPreDelay = REVERB_PROFILE_DEFAULTS[profile];
        clearActivePreset();
        syncUI();
      }
    },
    setReverbDucking(pct) {
      state.reverbDucking = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setReverbPreDelay(ms) {
      state.reverbPreDelay = Math.max(0, Math.min(80, Math.round(Number(ms) || 0)));
      clearActivePreset();
      syncUI();
    },
    setVocalReverb(pct) {
      state.reverbVocal = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setBeatReverb(pct) {
      state.reverbBeat = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
      clearActivePreset();
      syncUI();
    },
    setABCompare(enabled) {
      state.abCompare = Boolean(enabled);
      syncUI();
    },
    applyPreset(name) {
      applyPreset(name);
    },
    getState() {
      return { ...state };
    },
    measureIntegratedLufs(left, right, sr) {
      return BS1770LoudnessCore.measureIntegratedLUFS(left, right || left, sr || state.sampleRate);
    },
    getSeparationStatus() {
      return {
        engine: stemState.engine,
        provider: stemState.provider,
        separating: stemState.separating,
        liveReady: stemState.liveReady,
        ready: stemState.ready
      };
    }
  };

  // =========================================================================
  // 7. TRANSPORT: PLAY / PAUSE / SEEK / SKIP
  // =========================================================================
  async function startPlayback(fromSample = state.currentSample) {
    if (!decodedBuffer) return;
    await ensureAudioGraph(true);
    if (audioCtx.state === 'suspended') await audioCtx.resume();

    const maxSample = Math.max(0, decodedBuffer.length - 1);
    const pos = Math.max(0, Math.min(maxSample, fromSample));
    state.currentSample = pos;
    state.isPlaying = true;

    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'play', pos });
    } else {
      stopFallback();
      fbStartCtxTime = audioCtx.currentTime;
      fbStartOffset = pos / decodedBuffer.sampleRate;
      if (stemState.ready && stemState.beatBuffer && stemState.vocalBuffer && fbBeatGain && fbVocalGain) {
        fbBeatSource = audioCtx.createBufferSource();
        fbBeatSource.buffer = stemState.beatBuffer;
        fbBeatSource.loop = state.loop;
        fbBeatSource.playbackRate.value = state.speed;
        fbBeatSource.connect(fbBeatGain);

        fbVocalSource = audioCtx.createBufferSource();
        fbVocalSource.buffer = stemState.vocalBuffer;
        fbVocalSource.loop = state.loop;
        fbVocalSource.playbackRate.value = state.speed;
        fbVocalSource.connect(fbVocalGain);

        fbBeatSource.start(0, fbStartOffset);
        fbVocalSource.start(0, fbStartOffset);
        fbBeatSource.onended = () => {
          if (state.isPlaying && !state.loop) {
            state.isPlaying = false;
            state.currentSample = 0;
            updatePlayUI();
          }
        };
      } else {
        fbSource = audioCtx.createBufferSource();
        fbSource.buffer = decodedBuffer;
        fbSource.loop = state.loop;
        fbSource.playbackRate.value = state.speed;
        fbSource.connect(fbSourceBus);
        fbSource.start(0, fbStartOffset);
        fbSource.onended = () => {
          if (state.isPlaying && !state.loop) {
            state.isPlaying = false;
            state.currentSample = 0;
            updatePlayUI();
          }
        };
      }
    }
    updatePlayUI();
  }

  function stopFallback() {
    [fbSource, fbBeatSource, fbVocalSource].forEach((node) => {
      if (node) {
        try { node.onended = null; node.stop(); node.disconnect(); } catch (_) {}
      }
    });
    fbSource = null;
    fbBeatSource = null;
    fbVocalSource = null;
  }

  function pausePlayback() {
    if (!state.isPlaying) return;
    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'pause' });
    } else if ((fbSource || fbBeatSource) && decodedBuffer) {
      const elapsed = (audioCtx.currentTime - fbStartCtxTime) * state.speed;
      const sec = (fbStartOffset + elapsed) % decodedBuffer.duration;
      state.currentSample = Math.floor(sec * decodedBuffer.sampleRate);
      stopFallback();
    }
    state.isPlaying = false;
    saveTabUiState(true);
    updatePlayUI();
  }

  function seekToFraction(frac) {
    if (!decodedBuffer) return;
    const clamped = Math.max(0, Math.min(0.999, frac));
    const targetSample = Math.floor(clamped * decodedBuffer.length);
    state.currentSample = targetSample;
    saveTabUiState(true);
    if (stemState.separating && stemWorker) {
      stemWorker.postMessage({ type: 'reprioritize', jobId: stemState.jobId, sample: targetSample });
    }
    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'seek', pos: targetSample });
    } else if (state.isPlaying) {
      startPlayback(targetSample);
    }
  }

  function skipBySeconds(deltaSec) {
    if (!decodedBuffer) return;
    const deltaSamples = Math.round(deltaSec * state.speed * decodedBuffer.sampleRate);
    const nextSample = Math.max(0, Math.min(decodedBuffer.length - 1, state.currentSample + deltaSamples));
    state.currentSample = nextSample;
    saveTabUiState(true);
    if (stemState.separating && stemWorker) {
      stemWorker.postMessage({ type: 'reprioritize', jobId: stemState.jobId, sample: nextSample });
    }
    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'seek', pos: nextSample });
    } else if (state.isPlaying) {
      startPlayback(nextSample);
    }
  }

  // =========================================================================
  // 8. UNIVERSAL CLIENT-SIDE SEPARATION ENGINE (WEBGPU -> WASM SIMD)
  // =========================================================================
  const offlineResampleSupportCache = new Map();

  function detectPlatformProfile() {
    const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
    const maxTouch = (typeof navigator !== 'undefined' && navigator.maxTouchPoints) || 0;
    const isIOS = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/i.test(ua) && maxTouch > 1);
    const isAndroid = /Android/i.test(ua);
    const isMobile = isIOS || isAndroid || /webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua);
    let os = 'Desktop';
    if (isIOS) os = 'iOS';
    else if (isAndroid) os = 'Android';
    else if (/Windows/i.test(ua)) os = 'Windows';
    else if (/Macintosh|Mac OS/i.test(ua)) os = 'macOS';
    else if (/Linux/i.test(ua)) os = 'Linux';
    const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 2;
    const deviceMemory = (typeof navigator !== 'undefined' && navigator.deviceMemory) || (isMobile ? 4 : 8);
    return {
      os,
      isIOS,
      isAndroid,
      isMobile,
      platformLabel: isMobile ? `${os} Mobile` : `${os} (${cores}C)`,
      crossOriginIsolated: Boolean(window.crossOriginIsolated),
      deviceMemory,
      cores
    };
  }

  function resolveStemWaiters() {
    if (stemWaiters.length === 0) return;
    const list = stemWaiters.splice(0, stemWaiters.length);
    for (let i = 0; i < list.length; i++) list[i]();
  }

  function waitForStemSeparation() {
    if (!stemState.separating) return Promise.resolve();
    return new Promise((resolve) => stemWaiters.push(resolve));
  }

  async function canUseZeroPhaseOfflineResample(srcRate) {
    if (offlineResampleSupportCache.has(srcRate)) {
      return offlineResampleSupportCache.get(srcRate);
    }
    const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OAC) {
      offlineResampleSupportCache.set(srcRate, false);
      return false;
    }
    try {
      const inLen = 512;
      const centerIn = 256;
      const outLen = Math.max(64, Math.round(inLen * (44100 / srcRate)));
      const ctx = new OAC(1, outLen, 44100);
      const buf = ctx.createBuffer(1, inLen, srcRate);
      buf.getChannelData(0)[centerIn] = 1.0;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start(0);
      const rendered = await ctx.startRendering();
      const ch = rendered.getChannelData(0);
      let maxIdx = 0;
      let maxVal = -1;
      for (let i = 0; i < ch.length; i++) {
        const v = Math.abs(ch[i]);
        if (v > maxVal) { maxVal = v; maxIdx = i; }
      }
      const expected = centerIn * (44100 / srcRate);
      const ok = maxVal > 0.4 && Math.abs(maxIdx - expected) <= 0.8;
      offlineResampleSupportCache.set(srcRate, ok);
      return ok;
    } catch (_) {
      offlineResampleSupportCache.set(srcRate, false);
      return false;
    }
  }

  async function resampleTo44kOffline(buffer) {
    const srcRate = buffer.sampleRate;
    if (srcRate === 44100) return null;
    if (!(await canUseZeroPhaseOfflineResample(srcRate))) return null;
    const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const targetLen = Math.max(1, Math.round(buffer.length * (44100 / srcRate)));
    const ctx = new OAC(2, targetLen, 44100);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    src.start(0);
    const rendered = await ctx.startRendering();
    return {
      left: new Float32Array(rendered.getChannelData(0)),
      right: new Float32Array(rendered.numberOfChannels > 1 ? rendered.getChannelData(1) : rendered.getChannelData(0))
    };
  }

  function ensureStemWorker() {
    if (stemWorker) return stemWorker;
    stemWorker = new Worker(STEM_WORKER_URL, { type: 'module' });
    stemWorker.onerror = (err) => {
      console.error('[NeuralStemWorker] Worker error:', err);
      document.body.classList.remove('is-separating');
      stemState.separating = false;
      stemState.ready = stemState.liveReady;
      resolveStemWaiters();
      el.trackMeta.textContent = `${stemState.baseMeta} · Neural Stems Unavailable`;
      if (!isExporting) el.exportProgress.classList.remove('visible');
      showToast(`Neural worker error: ${err?.message || 'Check console / serve over HTTP(S)'}`, true);
    };
    stemWorker.onmessage = (e) => {
      const d = e.data;
      if (!d || d.jobId !== stemState.jobId) return;

      if (d.type === 'progress') {
        el.trackMeta.textContent = `${stemState.baseMeta} · ${d.detail}`;
        if (!isExporting) {
          el.exportProgress.classList.add('visible');
          el.exportStatus.textContent = d.detail;
          el.exportPct.textContent = `${d.pct}%`;
          el.exportBar.style.width = `${d.pct}%`;
        }
      } else if (d.type === 'chunk') {
        if (!decodedBuffer || !stemState.vocalL || !stemState.beatL) return;
        const origL = decodedBuffer.getChannelData(0);
        const origR = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : origL;
        const start = d.origStart;
        const count = Math.min(d.vocalL.length, origL.length - start);
        if (count <= 0) return;

        const bSliceL = new Float32Array(count);
        const bSliceR = new Float32Array(count);
        const vSliceL = d.vocalL;
        const vSliceR = d.vocalR;
        for (let i = 0; i < count; i++) {
          const gi = start + i;
          const vL = vSliceL[i];
          const vR = vSliceR[i];
          stemState.vocalL[gi] = vL;
          stemState.vocalR[gi] = vR;
          const bL = origL[gi] - vL;
          const bR = origR[gi] - vR;
          stemState.beatL[gi] = bL;
          stemState.beatR[gi] = bR;
          bSliceL[i] = bL;
          bSliceR[i] = bR;
        }

        const isFirst = !stemState.liveReady;
        stemState.liveReady = true;
        stemState.ready = true;
        stemState.engine = d.engine || stemState.engine;
        stemState.provider = d.provider || stemState.provider;

        if (stretchNode) {
          const vCopyL = new Float32Array(vSliceL.subarray(0, count));
          const vCopyR = new Float32Array(vSliceR.subarray(0, count));
          stretchNode.port.postMessage(
            { type: 'patchStems', origStart: start, beatL: bSliceL, beatR: bSliceR, vocalL: vCopyL, vocalR: vCopyR },
            [bSliceL.buffer, bSliceR.buffer, vCopyL.buffer, vCopyR.buffer]
          );
        }

        if (isFirst) {
          applyDSP(false);
          showToast(`Live Beat/Vocal mix ready (${d.provider}) · finishing track in background`);
        }
      } else if (d.type === 'done') {
        if (!decodedBuffer) return;
        const len = decodedBuffer.length;
        document.body.classList.remove('is-separating');
        stemState.separating = false;
        stemState.liveReady = true;
        stemState.ready = true;
        stemState.modelName = d.modelName;
        stemState.engine = d.engine || stemState.engine;
        stemState.provider = d.provider;
        resolveStemWaiters();

        if (d.stats) {
          console.info(
            `[Separation Benchmark] Platform: ${d.stats.platform} | Engine: ${d.stats.engine} | Provider/Threads: ${d.stats.providerDetail} | Batch: ${d.stats.batchSize} | Chunks: ${d.stats.chunks} | TimeToFirstAudio: ${d.stats.timeToFirstAudioMs}ms | Resample: ${d.stats.resampleMs}ms | STFT: ${d.stats.stftMs}ms | Inference: ${d.stats.inferenceMs}ms | iSTFT: ${d.stats.istftMs}ms | Total: ${(d.stats.totalMs / 1000).toFixed(2)}s`
          );
        }

        if (audioCtx && state.useFallback && stemState.beatL && stemState.vocalL) {
          const sr = decodedBuffer.sampleRate;
          const bBuf = audioCtx.createBuffer(2, len, sr);
          bBuf.copyToChannel(stemState.beatL, 0);
          bBuf.copyToChannel(stemState.beatR, 1);
          const vBuf = audioCtx.createBuffer(2, len, sr);
          vBuf.copyToChannel(stemState.vocalL, 0);
          vBuf.copyToChannel(stemState.vocalR, 1);
          stemState.beatBuffer = bBuf;
          stemState.vocalBuffer = vBuf;
          if (state.isPlaying && fbSource) {
            const elapsed = (audioCtx.currentTime - fbStartCtxTime) * state.speed;
            const curSample = Math.floor(((fbStartOffset + elapsed) % decodedBuffer.duration) * sr);
            startPlayback(curSample);
          }
        }

        if (stretchNode) {
          stretchNode.port.postMessage({ type: 'completeStems' });
        }

        el.trackMeta.textContent = `${stemState.baseMeta} · Neural Stems Ready (${d.provider})`;
        if (!isExporting) {
          el.exportBar.style.width = '100%';
          el.exportPct.textContent = '100%';
          el.exportStatus.textContent = `Neural Stems Ready (${d.modelName} · ${d.provider})`;
          setTimeout(() => {
            if (!isExporting && !stemState.separating) el.exportProgress.classList.remove('visible');
          }, 1800);
        }
        if (el.reverbSplitNotice) el.reverbSplitNotice.hidden = true;
        applyDSP(false);
        saveSeparatedStemsToStateDb(stemState.vocalL, stemState.vocalR, d.modelName, d.provider, d.engine);
        saveTabUiState(true);
        showToast(`Vocals & Beat separated (${d.provider})`);
      } else if (d.type === 'error') {
        document.body.classList.remove('is-separating');
        stemState.separating = false;
        stemState.ready = stemState.liveReady;
        resolveStemWaiters();
        el.trackMeta.textContent = `${stemState.baseMeta} · Neural Stems Unavailable`;
        if (!isExporting) el.exportProgress.classList.remove('visible');
        showToast(`Neural stem separation unavailable (${d.message}). Other studio controls remain active.`, true);
      }
    };
    return stemWorker;
  }

  function prewarmStemEngineIfCached() {
    if (window.location.protocol === 'file:') return;
    try {
      const worker = ensureStemWorker();
      worker.postMessage({ type: 'prewarm', runtimeInfo: detectPlatformProfile() });
    } catch (_) {}
  }

  if (typeof window !== 'undefined' && window.location.protocol !== 'file:') {
    const schedulePrewarm = () => {
      if (typeof requestIdleCallback === 'function') {
        requestIdleCallback(prewarmStemEngineIfCached, { timeout: 2500 });
      } else {
        setTimeout(prewarmStemEngineIfCached, 1200);
      }
    };
    if (document.readyState === 'complete') schedulePrewarm();
    else window.addEventListener('load', schedulePrewarm, { once: true });
  }

  const SeparationEngine = {
    async start(buffer, baseMeta) {
      stemState.jobId += 1;
      const jobId = stemState.jobId;
      if (stemWorker) {
        try { stemWorker.postMessage({ type: 'abort', jobId: jobId - 1 }); } catch (_) {}
      }
      resolveStemWaiters();

      const len = buffer.length;
      document.body.classList.add('is-separating');
      stemState.separating = true;
      stemState.liveReady = false;
      stemState.ready = false;
      stemState.beatL = new Float32Array(len);
      stemState.beatR = new Float32Array(len);
      stemState.vocalL = new Float32Array(len);
      stemState.vocalR = new Float32Array(len);
      stemState.beatBuffer = null;
      stemState.vocalBuffer = null;
      stemState.modelName = '';
      stemState.provider = '';
      stemState.engine = '';
      stemState.baseMeta = baseMeta;

      if (window.location.protocol === 'file:') {
        stemState.separating = false;
        resolveStemWaiters();
        el.trackMeta.textContent = `${baseMeta} · Open via http:// or https:// for AI Stems`;
        showToast('Open via http://localhost or https:// to run Neural Vocal/Beat separation.', true);
        return;
      }

      const profile = detectPlatformProfile();
      el.trackMeta.textContent = `${baseMeta} · Starting Neural Separation...`;
      if (!isExporting) {
        el.exportProgress.classList.add('visible');
        el.exportStatus.textContent = 'Preparing Neural Vocal/Beat Engine...';
        el.exportPct.textContent = '0%';
        el.exportBar.style.width = '0%';
      }

      // 100% In-Browser WebGPU (prewarmed single-shape / discrete auto-batch) -> Multi-Threaded WASM SIMD -> 1T Fallback
      try {
        const worker = ensureStemWorker();
        let left;
        let right;
        let preResampled44k = false;
        let resampleMs = 0;

        if (buffer.sampleRate !== 44100) {
          const tRes0 = performance.now();
          const resampled = await resampleTo44kOffline(buffer);
          if (jobId !== stemState.jobId) return;
          if (resampled) {
            left = resampled.left;
            right = resampled.right;
            preResampled44k = true;
            resampleMs = Math.round(performance.now() - tRes0);
          }
        }
        if (!preResampled44k) {
          left = new Float32Array(buffer.getChannelData(0));
          right = new Float32Array(buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : buffer.getChannelData(0));
        }

        worker.postMessage(
          {
            type: 'separate',
            jobId,
            sampleRate: buffer.sampleRate,
            origLen: buffer.length,
            playheadSample: state.currentSample,
            preResampled44k,
            resampleMs,
            runtimeInfo: profile,
            left,
            right
          },
          [left.buffer, right.buffer]
        );
      } catch (err) {
        if (jobId !== stemState.jobId) return;
        document.body.classList.remove('is-separating');
        stemState.separating = false;
        resolveStemWaiters();
        el.trackMeta.textContent = `${baseMeta} · Neural Stems Unavailable`;
        if (!isExporting) el.exportProgress.classList.remove('visible');
        showToast('Could not start neural separation worker. Other studio controls remain active.', true);
      }
    }
  };

  function startNeuralStemSeparation(buffer, baseMeta) {
    return SeparationEngine.start(buffer, baseMeta);
  }

  async function loadBufferIntoStudio(buffer, name, opts = {}) {
    await ensureAudioGraph(false);
    pausePlayback();

    decodedBuffer = buffer;
    state.trackName = name;
    state.hasTrack = true;
    state.durationSec = buffer.duration;
    state.currentSample = Math.max(0, Math.min(buffer.length - 1, opts.preserveSample || 0));
    window.__ialHasTrack = true;

    const left = buffer.getChannelData(0);
    const right = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : left;

    if (stretchNode) {
      const leftCopy = new Float32Array(left);
      const rightCopy = new Float32Array(right);
      stretchNode.port.postMessage(
        { type: 'load', left: leftCopy, right: rightCopy },
        [leftCopy.buffer, rightCopy.buffer]
      );
      if (state.currentSample > 0) {
        stretchNode.port.postMessage({ type: 'seek', pos: state.currentSample });
      }
    }

    const bars = 360;
    const peaks = new Float32Array(bars);
    const step = Math.max(1, Math.floor(left.length / bars));
    let maxP = 0.001;
    for (let i = 0; i < bars; i++) {
      let p = 0;
      const start = i * step;
      const end = Math.min(left.length, start + step);
      const stride = Math.max(1, Math.floor((end - start) / 40));
      for (let j = start; j < end; j += stride) {
        const v = Math.max(Math.abs(left[j]), Math.abs(right[j]));
        if (v > p) p = v;
      }
      peaks[i] = p;
      if (p > maxP) maxP = p;
    }
    for (let i = 0; i < bars; i++) peaks[i] /= maxP;
    waveformPeaks = peaks;
    if (typeof rebuildWaveformCache === 'function') rebuildWaveformCache();

    // Fast upload-time clip scanner for De-Clipper indicator
    let clipCount = 0;
    const scanStep = Math.max(1, Math.floor(left.length / 60000));
    let pL = 0, pR = 0;
    for (let i = 0; i < left.length; i += scanStep) {
      const aL = Math.abs(left[i]);
      const aR = Math.abs(right[i]);
      if (aL >= 0.985 || (scanStep === 1 && aL > 0.88 && Math.abs(left[i] - pL) < 1e-4) ||
          aR >= 0.985 || (scanStep === 1 && aR > 0.88 && Math.abs(right[i] - pR) < 1e-4)) {
        clipCount++;
      }
      pL = left[i]; pR = right[i];
    }
    if (el.clipBadge) el.clipBadge.hidden = clipCount < 8;

    const baseMeta = `${buffer.numberOfChannels === 2 ? 'Stereo' : 'Mono'} · ${formatTime(buffer.duration)}`;
    el.dropzone.classList.add('hidden');
    el.trackBar.classList.add('visible');
    el.btnChangeHeader.style.display = 'inline-flex';
    el.trackTitle.textContent = name;
    el.trackMeta.textContent = baseMeta;
    stemState.baseMeta = baseMeta;

    el.waveformEmpty.classList.add('hidden');
    el.waveformDecoding.classList.add('hidden');
    el.btnPlay.disabled = false;
    el.btnSkipBack.disabled = false;
    el.btnSkipFwd.disabled = false;
    el.btnExport.disabled = false;
    if (el.btnAbCompare) el.btnAbCompare.disabled = false;

    applyDSP(true);
    updatePlayUI();
    saveTabUiState(true);
    if (!opts.skipSeparation) {
      startNeuralStemSeparation(buffer, baseMeta);
    }
  }

  async function handleFileUpload(file) {
    try {
      window.__ialUserReplacedTrack = true;
      pausePlayback();
      el.waveformEmpty.classList.add('hidden');
      el.waveformDecoding.classList.remove('hidden');

      await ensureAudioGraph(false);
      const arrayBuf = await file.arrayBuffer();
      const rawCopy = arrayBuf.slice(0);
      const decoded = await audioCtx.decodeAudioData(arrayBuf.slice(0));
      applyDefaultControls();
      syncUI();
      await loadBufferIntoStudio(decoded, file.name);
      setTimeout(() => saveUploadedFileToStateDb(file.name, file.type, rawCopy), 150);
      showToast(`Loaded "${file.name}"`);
    } catch (err) {
      console.error(err);
      el.waveformDecoding.classList.add('hidden');
      if (!state.hasTrack) el.waveformEmpty.classList.remove('hidden');
      showToast('Could not decode this audio file. Try MP3, WAV, M4A, OGG, or FLAC.', true);
    } finally {
      el.fileInput.value = '';
    }
  }

  // =========================================================================
  // 9. UPGRADED 64-BAR MULTI-LAYERED LIQUID SPECTRUM VISUALIZER
  // =========================================================================
  const specCtx = el.specCanvas.getContext('2d');
  const waveCtx = el.waveCanvas.getContext('2d');
  const NUM_BARS = 64;
  const rawTargets = new Float32Array(NUM_BARS);
  const barHeights = new Float32Array(NUM_BARS);
  const barVelocities = new Float32Array(NUM_BARS);
  const peakCaps = new Float32Array(NUM_BARS);
  const peakHold = new Float32Array(NUM_BARS);
  const peakVel = new Float32Array(NUM_BARS);
  let fftBins = null;
  let liveBlend = 0.0;
  let bassGlowEnergy = 0.0;
  let specCssW = 640, specCssH = 140;
  let waveCssW = 640, waveCssH = 68;
  let cachedDpr = 1;
  let lastRenderDrawMs = 0;
  const waveGrayCanvas = document.createElement('canvas');
  const waveBlueCanvas = document.createElement('canvas');
  const waveGrayCtx = waveGrayCanvas.getContext('2d');
  const waveBlueCtx = waveBlueCanvas.getContext('2d');

  function rebuildWaveformCache() {
    const ww = Math.max(1, waveCssW);
    const wh = Math.max(1, waveCssH);
    const dpr = cachedDpr || 1;
    const pw = Math.max(1, Math.floor(ww * dpr));
    const ph = Math.max(1, Math.floor(wh * dpr));
    if (waveGrayCanvas.width !== pw || waveGrayCanvas.height !== ph) {
      waveGrayCanvas.width = pw; waveGrayCanvas.height = ph;
      waveBlueCanvas.width = pw; waveBlueCanvas.height = ph;
    }
    waveGrayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    waveBlueCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    waveGrayCtx.clearRect(0, 0, ww, wh);
    waveBlueCtx.clearRect(0, 0, ww, wh);
    if (!waveformPeaks) return;
    const n = waveformPeaks.length;
    const bw = ww / n;
    const barDrawW = Math.max(1, bw - 0.8);
    const midY = wh * 0.5;
    waveGrayCtx.fillStyle = '#CBD5E1';
    waveBlueCtx.fillStyle = '#2563EB';
    for (let i = 0; i < n; i++) {
      const x = i * bw;
      const amp = Math.max(0.06, waveformPeaks[i]) * (wh * 0.42);
      waveGrayCtx.fillRect(x, midY - amp, barDrawW, amp * 2);
      waveBlueCtx.fillRect(x, midY - amp, barDrawW, amp * 2);
    }
  }

  function resizeCanvases() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cachedDpr = dpr;
    const sRect = el.specCanvas.parentElement.getBoundingClientRect();
    specCssW = Math.max(1, sRect.width);
    specCssH = Math.max(1, sRect.height);
    el.specCanvas.width = Math.max(1, Math.floor(specCssW * dpr));
    el.specCanvas.height = Math.max(1, Math.floor(specCssH * dpr));
    specCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const wRect = el.waveCanvas.parentElement.getBoundingClientRect();
    waveCssW = Math.max(1, wRect.width);
    waveCssH = Math.max(1, wRect.height);
    el.waveCanvas.width = Math.max(1, Math.floor(waveCssW * dpr));
    el.waveCanvas.height = Math.max(1, Math.floor(waveCssH * dpr));
    waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    rebuildWaveformCache();
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
    ctx.fill();
  }

  function renderLoop(timestamp) {
    requestAnimationFrame(renderLoop);
    const nowMs = timestamp || performance.now();
    // Keep 60fps when actively playing; pace idle spectrum to ~20fps while WebGPU separates to prevent compositor contention
    if (stemState.separating && !state.isPlaying && (nowMs - lastRenderDrawMs) < 48) {
      return;
    }
    lastRenderDrawMs = nowMs;
    const t = nowMs * 0.001;

    if (state.isPlaying && state.useFallback && fbSource && decodedBuffer) {
      const elapsed = (audioCtx.currentTime - fbStartCtxTime) * state.speed;
      const sec = (fbStartOffset + elapsed) % decodedBuffer.duration;
      state.currentSample = Math.floor(sec * decodedBuffer.sampleRate);
    }

    // --- A. 64-Bar Multi-Layered Liquid Spectrum Visualizer (Zero layout reads, zero shadowBlur stalls) ---
    const sw = specCssW;
    const sh = specCssH;
    specCtx.clearRect(0, 0, sw, sh);

    const baselineY = sh * 0.76;
    const maxBarH = baselineY - 16;
    const reflMaxH = sh - baselineY - 6;

    const padX = 14;
    const usableW = sw - padX * 2;
    const slotW = usableW / NUM_BARS;
    const barW = Math.max(2.2, slotW * 0.60);
    const barOffset = (slotW - barW) * 0.5;

    const isLive = Boolean(analyserFFT && state.isPlaying);
    liveBlend += ((isLive ? 1.0 : 0.0) - liveBlend) * 0.08;

    if (isLive) {
      if (!fftBins || fftBins.length !== analyserFFT.frequencyBinCount) {
        fftBins = new Uint8Array(analyserFFT.frequencyBinCount);
      }
      analyserFFT.getByteFrequencyData(fftBins);
    }

    const sr = audioCtx ? audioCtx.sampleRate : 48000;
    const nyquist = sr * 0.5;
    const binCount = fftBins ? fftBins.length : 1024;
    const minFreq = 24;
    const maxFreq = Math.min(18000, nyquist * 0.95);
    const logRatio = Math.log(maxFreq / minFreq);

    let subSum = 0;
    let subCount = 0;
    for (let i = 0; i < NUM_BARS; i++) {
      const w1 = Math.sin(t * 1.85 - i * 0.21) * 0.5 + 0.5;
      const w2 = Math.sin(t * 1.12 + i * 0.13) * 0.5 + 0.5;
      const w3 = Math.sin(t * 0.65 - i * 0.07) * 0.5 + 0.5;
      const arch = Math.sin((i / (NUM_BARS - 1)) * Math.PI);
      const idleVal = 0.055 + (0.085 * w1 + 0.055 * w2 + 0.035 * w3) * (0.35 + 0.65 * arch);

      let liveVal = 0.02;
      if (isLive && fftBins) {
        const f0 = minFreq * Math.exp((i / NUM_BARS) * logRatio);
        const f1 = minFreq * Math.exp(((i + 1) / NUM_BARS) * logRatio);
        const b0 = Math.max(1, Math.floor((f0 / nyquist) * binCount));
        const b1 = Math.min(binCount - 1, Math.max(b0, Math.ceil((f1 / nyquist) * binCount)));

        let peak = 0;
        let sum = 0;
        for (let b = b0; b <= b1; b++) {
          const v = fftBins[b] / 255.0;
          if (v > peak) peak = v;
          sum += v;
        }
        const avg = sum / (b1 - b0 + 1);
        const raw = peak * 0.65 + avg * 0.35;
        const tilt = 0.90 + 0.24 * (i / NUM_BARS);
        liveVal = Math.min(1.0, Math.pow(raw * tilt, 1.12));

        if (f0 <= 110) {
          subSum += liveVal;
          subCount++;
        }
      }

      rawTargets[i] = idleVal * (1.0 - liveBlend) + liveVal * liveBlend;
    }

    const targetBassGlow = subCount > 0 ? (subSum / subCount) * liveBlend : 0.0;
    bassGlowEnergy += (targetBassGlow - bassGlowEnergy) * 0.16;

    for (let i = 0; i < NUM_BARS; i++) {
      const prev = rawTargets[i > 0 ? i - 1 : 0];
      const next = rawTargets[i < NUM_BARS - 1 ? i + 1 : NUM_BARS - 1];
      const blended = rawTargets[i] * 0.72 + (prev + next) * 0.14;

      const cur = barHeights[i];
      if (blended > cur) {
        barVelocities[i] += (blended - cur) * 0.38;
        barVelocities[i] *= 0.60;
        barHeights[i] = Math.min(1.0, cur + barVelocities[i]);
      } else {
        barVelocities[i] *= 0.45;
        barHeights[i] = cur + (blended - cur) * 0.14;
      }

      if (barHeights[i] >= peakCaps[i]) {
        peakCaps[i] = barHeights[i];
        peakHold[i] = 10;
        peakVel[i] = 0;
      } else if (peakHold[i] > 0) {
        peakHold[i]--;
      } else {
        peakVel[i] += 0.00052;
        peakCaps[i] = Math.max(barHeights[i], peakCaps[i] - peakVel[i]);
      }
    }

    if (bassGlowEnergy > 0.015) {
      const auraX = padX + usableW * 0.17;
      const auraY = baselineY - maxBarH * 0.28;
      const auraR = Math.max(90, sw * 0.26) * (0.85 + 0.35 * bassGlowEnergy);
      const auraGrad = specCtx.createRadialGradient(auraX, auraY, 6, auraX, auraY, auraR);
      auraGrad.addColorStop(0.0, `rgba(37, 99, 235, ${(0.18 * bassGlowEnergy).toFixed(3)})`);
      auraGrad.addColorStop(0.55, `rgba(59, 130, 246, ${(0.07 * bassGlowEnergy).toFixed(3)})`);
      auraGrad.addColorStop(1.0, 'rgba(37, 99, 235, 0.0)');
      specCtx.fillStyle = auraGrad;
      specCtx.fillRect(0, 0, sw, baselineY);
    }

    specCtx.beginPath();
    const firstX = padX + barOffset + barW * 0.5;
    const firstY = baselineY - Math.max(4, barHeights[0] * maxBarH * 0.92);
    specCtx.moveTo(firstX, baselineY);
    specCtx.lineTo(firstX, firstY);

    for (let i = 0; i < NUM_BARS - 1; i++) {
      const x1 = padX + i * slotW + barOffset + barW * 0.5;
      const y1 = baselineY - Math.max(4, barHeights[i] * maxBarH * 0.92);
      const x2 = padX + (i + 1) * slotW + barOffset + barW * 0.5;
      const y2 = baselineY - Math.max(4, barHeights[i + 1] * maxBarH * 0.92);
      specCtx.quadraticCurveTo(x1, y1, (x1 + x2) * 0.5, (y1 + y2) * 0.5);
    }
    const lastX = padX + (NUM_BARS - 1) * slotW + barOffset + barW * 0.5;
    const lastY = baselineY - Math.max(4, barHeights[NUM_BARS - 1] * maxBarH * 0.92);
    specCtx.lineTo(lastX, lastY);
    specCtx.lineTo(lastX, baselineY);
    specCtx.closePath();

    const ribbonAlpha = 0.08 + 0.04 * liveBlend;
    specCtx.fillStyle = `rgba(37, 99, 235, ${ribbonAlpha.toFixed(3)})`;
    specCtx.fill();

    specCtx.beginPath();
    specCtx.moveTo(firstX, firstY);
    for (let i = 0; i < NUM_BARS - 1; i++) {
      const x1 = padX + i * slotW + barOffset + barW * 0.5;
      const y1 = baselineY - Math.max(4, barHeights[i] * maxBarH * 0.92);
      const x2 = padX + (i + 1) * slotW + barOffset + barW * 0.5;
      const y2 = baselineY - Math.max(4, barHeights[i + 1] * maxBarH * 0.92);
      specCtx.quadraticCurveTo(x1, y1, (x1 + x2) * 0.5, (y1 + y2) * 0.5);
    }
    specCtx.lineTo(lastX, lastY);
    specCtx.strokeStyle = `rgba(37, 99, 235, ${(0.20 + 0.08 * liveBlend).toFixed(3)})`;
    specCtx.lineWidth = 1.5;
    specCtx.stroke();

    specCtx.fillStyle = '#E2E8F0';
    specCtx.fillRect(padX, baselineY, usableW, 1);

    const activeAlpha = 0.22 + 0.78 * liveBlend;
    const barGrad = specCtx.createLinearGradient(0, baselineY - maxBarH, 0, baselineY);
    barGrad.addColorStop(0.0, `rgba(96, 165, 250, ${activeAlpha.toFixed(3)})`);
    barGrad.addColorStop(0.45, `rgba(37, 99, 235, ${activeAlpha.toFixed(3)})`);
    barGrad.addColorStop(1.0, `rgba(29, 78, 216, ${activeAlpha.toFixed(3)})`);

    const reflGrad = specCtx.createLinearGradient(0, baselineY, 0, sh);
    reflGrad.addColorStop(0.0, `rgba(37, 99, 235, ${(0.14 * (0.4 + 0.6 * liveBlend)).toFixed(3)})`);
    reflGrad.addColorStop(1.0, 'rgba(37, 99, 235, 0.0)');

    for (let i = 0; i < NUM_BARS; i++) {
      const x = padX + i * slotW + barOffset;
      const val = barHeights[i];
      const hBar = Math.max(3, val * maxBarH);
      const yBar = baselineY - hBar;

      specCtx.fillStyle = barGrad;
      drawRoundedRect(specCtx, x, yBar, barW, hBar, barW * 0.5);

      const hRefl = Math.min(reflMaxH, hBar * 0.30);
      if (hRefl > 1) {
        specCtx.fillStyle = reflGrad;
        drawRoundedRect(specCtx, x, baselineY + 2, barW, hRefl, barW * 0.5);
      }

      if (liveBlend > 0.05 && peakCaps[i] > 0.05) {
        const capY = baselineY - Math.max(3, peakCaps[i] * maxBarH) - 4.5;
        specCtx.fillStyle = `rgba(29, 78, 216, ${(0.85 * liveBlend).toFixed(3)})`;
        drawRoundedRect(specCtx, x, capY, barW, 2.4, 1.2);
      }
    }

    // --- B. Integrated Scrubbable Waveform Timeline (Cached Offscreen Blit) ---
    const ww = waveCssW;
    const wh = waveCssH;
    waveCtx.clearRect(0, 0, ww, wh);

    if (waveformPeaks && decodedBuffer) {
      const progress = Math.max(0, Math.min(1, state.currentSample / Math.max(1, decodedBuffer.length)));
      const playX = progress * ww;
      waveCtx.drawImage(waveGrayCanvas, 0, 0, ww, wh);
      if (playX > 0.5) {
        waveCtx.save();
        waveCtx.beginPath();
        waveCtx.rect(0, 0, playX, wh);
        waveCtx.clip();
        waveCtx.drawImage(waveBlueCanvas, 0, 0, ww, wh);
        waveCtx.restore();
      }
      waveCtx.fillStyle = '#1D4ED8';
      waveCtx.fillRect(playX - 1, 0, 2, wh);
    }

    // --- C. Effective Time Readout (adjusted by speed) ---
    if (decodedBuffer) {
      const curSec = (state.currentSample / decodedBuffer.sampleRate) / state.speed;
      const totSec = decodedBuffer.duration / state.speed;
      el.timeCurrent.textContent = formatTime(curSec);
      el.timeTotal.textContent = formatTime(totSec);
    }

    // --- D. Stereo Peak, LUFS & Combined Master GR Meter (Compositor Transform Only) ---
    if (state.isPlaying) {
      const pL = liveMeter.peakL || 0;
      const pR = liveMeter.peakR || 0;
      const compGr = masterCompNode ? Math.min(0, masterCompNode.reduction || 0) : 0;
      const limGr = liveMeter.grDb || 0;
      const totalGr = compGr + limGr;

      el.meterL.style.transform = `scaleX(${Math.min(1, Math.max(0, pL)).toFixed(4)})`;
      el.meterR.style.transform = `scaleX(${Math.min(1, Math.max(0, pR)).toFixed(4)})`;
      el.meterGrBar.style.transform = `scaleX(${Math.min(1, Math.abs(totalGr) / 12).toFixed(4)})`;

      const maxP = Math.max(pL, pR);
      const db = maxP > 0.00001 ? 20 * Math.log10(maxP) : -Infinity;
      el.meterDb.textContent = isFinite(db) ? `${db.toFixed(1)} dBFS` : '-∞ dBFS';
      el.meterGr.textContent = `GR ${totalGr.toFixed(1)} dB`;
      if (el.meterLufs) {
        const lufs = liveMeter.shortTermLufs;
        el.meterLufs.textContent = isFinite(lufs) ? `${lufs.toFixed(1)} LUFS` : '-∞ LUFS';
      }
    } else {
      el.meterL.style.transform = 'scaleX(0)';
      el.meterR.style.transform = 'scaleX(0)';
      el.meterGrBar.style.transform = 'scaleX(0)';
      el.meterDb.textContent = '-∞ dBFS';
      el.meterGr.textContent = 'GR 0.0 dB';
      if (el.meterLufs) el.meterLufs.textContent = '-∞ LUFS';
    }
  }

  // =========================================================================
  // 10. PRO MASTERING EXPORTER (24-BIT / 16-BIT TPDF WAV, 320K MP3, STEMS & LUFS)
  // =========================================================================
  function writeWavHeader(view, n, sampleRate, bitsPerSample) {
    const bytesPerSample = bitsPerSample >> 3;
    const blockAlign = 2 * bytesPerSample;
    const dataSize = n * blockAlign;
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 2, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitsPerSample, true);
    writeStr(36, 'data');
    view.setUint32(40, dataSize, true);
  }

  function encodeWav16TPDF(left, right, sampleRate) {
    const n = left.length;
    const buf = new ArrayBuffer(44 + n * 4);
    const view = new DataView(buf);
    writeWavHeader(view, n, sampleRate, 16);
    let off = 44;
    for (let i = 0; i < n; i++) {
      const dL = (Math.random() - Math.random()) / 32768.0;
      const dR = (Math.random() - Math.random()) / 32768.0;
      const sL = Math.max(-1, Math.min(1, left[i] + dL));
      const sR = Math.max(-1, Math.min(1, right[i] + dR));
      view.setInt16(off, sL < 0 ? Math.round(sL * 32768) : Math.round(sL * 32767), true);
      view.setInt16(off + 2, sR < 0 ? Math.round(sR * 32768) : Math.round(sR * 32767), true);
      off += 4;
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  function encodeWav24TPDF(left, right, sampleRate) {
    const n = left.length;
    const buf = new ArrayBuffer(44 + n * 6);
    const view = new DataView(buf);
    writeWavHeader(view, n, sampleRate, 24);
    let off = 44;
    for (let i = 0; i < n; i++) {
      const dL = (Math.random() - Math.random()) / 8388608.0;
      const dR = (Math.random() - Math.random()) / 8388608.0;
      const sL = Math.max(-1, Math.min(1, left[i] + dL));
      const sR = Math.max(-1, Math.min(1, right[i] + dR));
      const qL = Math.max(-8388608, Math.min(8388607, sL < 0 ? Math.round(sL * 8388608) : Math.round(sL * 8388607)));
      const qR = Math.max(-8388608, Math.min(8388607, sR < 0 ? Math.round(sR * 8388608) : Math.round(sR * 8388607)));
      view.setUint8(off, qL & 0xff);
      view.setUint8(off + 1, (qL >> 8) & 0xff);
      view.setUint8(off + 2, (qL >> 16) & 0xff);
      view.setUint8(off + 3, qR & 0xff);
      view.setUint8(off + 4, (qR >> 8) & 0xff);
      view.setUint8(off + 5, (qR >> 16) & 0xff);
      off += 6;
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  let lameModulePromise = null;
  async function loadLameEncoder() {
    if (!lameModulePromise) {
      lameModulePromise = import('https://cdn.jsdelivr.net/npm/@breezystack/lamejs@1.2.7/dist/lamejs.js')
        .catch((err) => {
          lameModulePromise = null;
          throw err;
        });
    }
    return await lameModulePromise;
  }

  async function encodeMp3320(left, right, sampleRate, onProgress) {
    const lameMod = await loadLameEncoder();
    const Mp3Encoder = lameMod.Mp3Encoder || (lameMod.default && lameMod.default.Mp3Encoder);
    if (!Mp3Encoder) throw new Error('MP3 encoder unavailable');
    const encoder = new Mp3Encoder(2, sampleRate, 320);
    const n = left.length;
    const frameSize = 1152;
    const chunkL = new Int16Array(frameSize);
    const chunkR = new Int16Array(frameSize);
    const mp3Parts = [];
    let frameCount = 0;

    for (let i = 0; i < n; i += frameSize) {
      const count = Math.min(frameSize, n - i);
      for (let j = 0; j < count; j++) {
        const sL = Math.max(-1, Math.min(1, left[i + j]));
        const sR = Math.max(-1, Math.min(1, right[i + j]));
        chunkL[j] = sL < 0 ? Math.round(sL * 32768) : Math.round(sL * 32767);
        chunkR[j] = sR < 0 ? Math.round(sR * 32768) : Math.round(sR * 32767);
      }
      const enc = encoder.encodeBuffer(
        count === frameSize ? chunkL : chunkL.subarray(0, count),
        count === frameSize ? chunkR : chunkR.subarray(0, count)
      );
      if (enc && enc.length > 0) mp3Parts.push(new Uint8Array(enc));
      frameCount++;
      if (frameCount % 64 === 0) {
        if (onProgress) onProgress(Math.min(99, 82 + Math.round((i / n) * 16)));
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    const tail = encoder.flush();
    if (tail && tail.length > 0) mp3Parts.push(new Uint8Array(tail));
    return new Blob(mp3Parts, { type: 'audio/mpeg' });
  }

  async function renderProcessedBuffers(stemMode, targetLufsStr, onProgress) {
    const sr = decodedBuffer.sampleRate;
    const rate = state.speed;
    const effBass = computeEffectiveBassAmount(state.bass, state.volume, state.autoLoudness);
    const beatGain = stemMode === 'vocal' ? 0.0 : stemPctToGain(state.beatIntensity);
    const vocalGain = stemMode === 'beat' ? 0.0 : stemPctToGain(state.vocalIntensity);
    const splitActive = state.reverbMode === 'split' && stemState.ready;
    const mainReverbMix = splitActive
      ? (stemMode === 'vocal' ? 0.0 : state.reverbBeat / 100.0)
      : (state.reverb / 100.0);
    const vocalReverbMix = splitActive ? (state.reverbVocal / 100.0) : 0.0;
    const activeMixForTail = Math.max(mainReverbMix, vocalReverbMix);
    const smoothAmt = state.hfSmooth / 100.0;
    const volGain = volumeToGain(state.volume);
    const subDriveGain = 1.25 * Math.pow(effBass, 0.88);
    const mudCutDb = -2.5 * effBass;

    const tailSec = activeMixForTail > 0.001 ? 4.0 : 0.15;
    const totalFrames = Math.ceil(((decodedBuffer.duration / rate) + tailSec) * sr);

    const srcL = decodedBuffer.getChannelData(0);
    const srcR = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : srcL;

    const stretchBeat = new PhaseLockedStretchCore(sr);
    stretchBeat.loadBuffers(srcL, srcR);
    if (stemState.ready && stemState.beatL && stemState.vocalL) {
      stretchBeat.loadStems(stemState.beatL, stemState.beatR, stemState.vocalL, stemState.vocalR, true);
    }
    stretchBeat.targetBeatGain = beatGain;
    stretchBeat.beatGainSmooth = beatGain;
    stretchBeat.targetVocalGain = splitActive ? 0.0 : vocalGain;
    stretchBeat.vocalGainSmooth = splitActive ? 0.0 : vocalGain;
    stretchBeat.speed = rate;
    stretchBeat.pitchOn = state.pitchOn;
    stretchBeat.pitchSemitones = state.pitchSemitones;
    stretchBeat.loop = false;
    stretchBeat.playing = true;
    stretchBeat.fadeGain = 1.0;

    let stretchVocal = null;
    if (splitActive && vocalGain > 0.0001) {
      stretchVocal = new PhaseLockedStretchCore(sr);
      stretchVocal.loadBuffers(srcL, srcR);
      stretchVocal.loadStems(stemState.beatL, stemState.beatR, stemState.vocalL, stemState.vocalR, true);
      stretchVocal.targetBeatGain = 0.0;
      stretchVocal.beatGainSmooth = 0.0;
      stretchVocal.targetVocalGain = vocalGain;
      stretchVocal.vocalGainSmooth = vocalGain;
      stretchVocal.speed = rate;
      stretchVocal.pitchOn = state.pitchOn;
      stretchVocal.pitchSemitones = state.pitchSemitones;
      stretchVocal.loop = false;
      stretchVocal.playing = true;
      stretchVocal.fadeGain = 1.0;
    }

    const condMain = new InputConditionerCore(sr);
    condMain.declipMix = state.declipOn ? 1.0 : 0.0;
    const condVocal = splitActive ? new InputConditionerCore(sr) : null;
    if (condVocal) condVocal.declipMix = state.declipOn ? 1.0 : 0.0;

    const mainHpf = new BiquadDF2T('highpass', 24.0, 0.707, 0.0, sr);
    const mainMud = new BiquadDF2T('peaking', 260.0, 1.4, mudCutDb, sr);
    const bassCore = new AiryBassAddonCore(sr);
    bassCore.amtSmooth = effBass;

    const subLp1 = new BiquadDF2T('lowpass', 95.0, 0.707, 0.0, sr);
    const subLp2 = new BiquadDF2T('lowpass', 95.0, 0.707, 0.0, sr);
    const subSynth = new VelvetSubSynthCore(sr);
    subSynth.amtSmooth = effBass;
    const subComp = new SoftKneeCompressorCore(sr, -24.0, 12.0, 4.0, 0.015, 0.08);
    const subMono = new SubMonoMakerCore(sr);
    subMono.mixSmooth = state.subMonoOn ? 1.0 : 0.0;

    const reverb = new Dattorro3DLoFiCore(sr);
    reverb.setProfile(state.reverbProfile);
    reverb.mixSmooth = mainReverbMix;
    const vocalReverb = splitActive ? new Dattorro3DLoFiCore(sr) : null;
    if (vocalReverb) {
      vocalReverb.setProfile(state.reverbProfile);
      vocalReverb.mixSmooth = vocalReverbMix;
    }

    const hfSmooth = new HighFreqSmoothnessCore(sr);
    hfSmooth.amtSmooth = smoothAmt;
    hfSmooth.revSmooth = activeMixForTail;

    const masterComp = new SoftKneeCompressorCore(sr, -1.5, 0.0, 20.0, 0.001, 0.05);
    const limiter = new LookaheadLimiterCore(sr, 0.985);
    limiter.volSmooth = 1.0;

    // Exact deterministic lookahead alignment: InputConditioner (48) + Limiter (5ms)
    const latencyPad = condMain.lookahead + limiter.lookahead;
    const renderTotal = totalFrames + latencyPad;
    const outL = new Float32Array(totalFrames);
    const outR = new Float32Array(totalFrames);

    const blockSize = 1024;
    const mk = () => [new Float32Array(blockSize), new Float32Array(blockSize)];
    const [stL, stR] = mk(), [cdL, cdR] = mk(), [stVL, stVR] = mk(), [cdVL, cdVR] = mk();
    const [mnL, mnR] = mk(), [bsL, bsR] = mk(), [sbL, sbR] = mk(), [ssL, ssR] = mk();
    const [scL, scR] = mk(), [smL, smR] = mk(), [rvL, rvR] = mk(), [rvVL, rvVR] = mk();
    const [hfL, hfR] = mk(), [mcL, mcR] = mk(), [lmL, lmR] = mk();

    const declipTarget = state.declipOn ? 1.0 : 0.0;
    const subMonoTarget = state.subMonoOn ? 1.0 : 0.0;
    const duckAmt = state.reverbDucking / 100.0;
    const preMs = state.reverbPreDelay;

    let processed = 0;
    let chunkCounter = 0;

    while (processed < renderTotal) {
      const count = Math.min(blockSize, renderTotal - processed);
      const sub = (a) => (count === blockSize ? a : a.subarray(0, count));
      const sL = sub(stL), sR = sub(stR), dL = sub(cdL), dR = sub(cdR);
      const sVL = sub(stVL), sVR = sub(stVR), dVL = sub(cdVL), dVR = sub(cdVR);
      const mL = sub(mnL), mR = sub(mnR), bL = sub(bsL), bR = sub(bsR);
      const pL = sub(sbL), pR = sub(sbR), yL = sub(ssL), yR = sub(ssR);
      const cL = sub(scL), cR = sub(scR), mmL = sub(smL), mmR = sub(smR);
      const rL = sub(rvL), rR = sub(rvR), rVL = sub(rvVL), rVR = sub(rvVR);
      const hL = sub(hfL), hR = sub(hfR), kL = sub(mcL), kR = sub(mcR), lL = sub(lmL), lR = sub(lmR);

      stretchBeat.renderBlock(sL, sR);
      condMain.processBlock(sL, sR, dL, dR, declipTarget);

      if (stretchVocal && condVocal) {
        stretchVocal.renderBlock(sVL, sVR);
        condVocal.processBlock(sVL, sVR, dVL, dVR, declipTarget);
      } else {
        dVL.fill(0); dVR.fill(0);
      }

      // Stage 2: Main + Velvet Sub + Side-Only Sub-Mono (only Beat/Combined; Vocal bypasses Bass in Split mode)
      for (let i = 0; i < count; i++) {
        mL[i] = mainMud.procL(mainHpf.procL(dL[i]));
        mR[i] = mainMud.procR(mainHpf.procR(dR[i]));
      }
      bassCore.processBlock(mL, mR, bL, bR, effBass);

      if (effBass > 0.0005 && (beatGain > 0.0001 || !splitActive)) {
        for (let i = 0; i < count; i++) {
          pL[i] = subLp2.procL(subLp1.procL(dL[i]));
          pR[i] = subLp2.procR(subLp1.procR(dR[i]));
        }
        subSynth.processBlock(pL, pR, yL, yR, effBass);
        subComp.processBlock(yL, yR, cL, cR);
        for (let i = 0; i < count; i++) {
          bL[i] += cL[i] * subDriveGain;
          bR[i] += cR[i] * subDriveGain;
        }
      }
      subMono.processBlock(bL, bR, mmL, mmR, subMonoTarget);

      // Stage 3: Hybrid Split / Combined Spatial Reverb
      if (splitActive && vocalReverb) {
        reverb.processBlock(mmL, mmR, rL, rR, mainReverbMix, duckAmt, preMs, stretchVocal ? dVL : null, stretchVocal ? dVR : null);
        if (stretchVocal && vocalGain > 0.0001) {
          vocalReverb.processBlock(dVL, dVR, rVL, rVR, vocalReverbMix, duckAmt, preMs, dVL, dVR);
          for (let i = 0; i < count; i++) {
            rL[i] += rVL[i];
            rR[i] += rVR[i];
          }
        }
      } else {
        reverb.processBlock(mmL, mmR, rL, rR, mainReverbMix, duckAmt, preMs, null, null);
      }

      // Stage 4: Adaptive HF Smoothness
      hfSmooth.processBlock(rL, rR, hL, hR, smoothAmt, activeMixForTail);

      // Stage 5: Headroom Restore (*2.0) + Track Volume -> Soft Guard -> Comp -> 2x Limiter -> 0.95 Ceiling
      const gStage5 = volGain * 2.0;
      for (let i = 0; i < count; i++) {
        hL[i] = softBusGuardSample(hL[i] * gStage5);
        hR[i] = softBusGuardSample(hR[i] * gStage5);
      }
      masterComp.processBlock(hL, hR, kL, kR);
      limiter.processBlock(kL, kR, lL, lR, 1.0, 0.95);

      for (let i = 0; i < count; i++) {
        const outIdx = (processed + i) - latencyPad;
        if (outIdx >= 0 && outIdx < totalFrames) {
          outL[outIdx] = lL[i] * 0.95;
          outR[outIdx] = lR[i] * 0.95;
        }
      }

      processed += count;
      chunkCounter++;
      if (chunkCounter % 16 === 0 && onProgress) {
        onProgress(Math.min(70, Math.round((processed / renderTotal) * 70)));
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    // 2-Pass BS.1770-4 Integrated LUFS Normalization through 2x Oversampled True-Peak Limiter
    if (targetLufsStr === '-14' || targetLufsStr === '-9') {
      const targetLufs = parseFloat(targetLufsStr);
      const tpCeiling = targetLufs <= -12 ? Math.pow(10, -1.0 / 20.0) : Math.pow(10, -0.5 / 20.0);
      let curLufs = BS1770LoudnessCore.measureIntegratedLUFS(outL, outR, sr);
      if (isFinite(curLufs) && curLufs > -65) {
        for (let pass = 0; pass < 2; pass++) {
          const deltaDb = Math.max(-24, Math.min(24, targetLufs - curLufs));
          if (Math.abs(deltaDb) < 0.15) break;
          const gain = Math.pow(10.0, deltaDb / 20.0);
          const normLimiter = new LookaheadLimiterCore(sr, tpCeiling);
          normLimiter.volSmooth = 1.0;
          const pad = normLimiter.lookahead;
          const nTotal = totalFrames + pad;
          const tmpInL = new Float32Array(blockSize), tmpInR = new Float32Array(blockSize);
          const tmpOutL = new Float32Array(blockSize), tmpOutR = new Float32Array(blockSize);
          const normedL = new Float32Array(totalFrames), normedR = new Float32Array(totalFrames);
          for (let pos = 0; pos < nTotal; pos += blockSize) {
            const cnt = Math.min(blockSize, nTotal - pos);
            for (let j = 0; j < cnt; j++) {
              const idx = pos + j;
              tmpInL[j] = idx < totalFrames ? outL[idx] * gain : 0;
              tmpInR[j] = idx < totalFrames ? outR[idx] * gain : 0;
            }
            normLimiter.processBlock(tmpInL.subarray(0, cnt), tmpInR.subarray(0, cnt), tmpOutL.subarray(0, cnt), tmpOutR.subarray(0, cnt), 1.0, 1.0);
            for (let j = 0; j < cnt; j++) {
              const wIdx = (pos + j) - pad;
              if (wIdx >= 0 && wIdx < totalFrames) {
                normedL[wIdx] = tmpOutL[j];
                normedR[wIdx] = tmpOutR[j];
              }
            }
          }
          outL.set(normedL);
          outR.set(normedR);
          curLufs = BS1770LoudnessCore.measureIntegratedLUFS(outL, outR, sr);
          if (onProgress) onProgress(75 + pass * 5);
        }
      }
    }

    return { left: outL, right: outR, sampleRate: sr };
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  async function exportStudioWav() {
    if (!decodedBuffer) return;
    isExporting = true;
    el.btnExport.disabled = true;
    if (el.exportOptionsPanel) el.exportOptionsPanel.hidden = true;
    if (el.btnExportOptions) el.btnExportOptions.setAttribute('aria-expanded', 'false');
    el.exportBtnLabel.textContent = 'Rendering...';
    el.exportProgress.classList.add('visible');

    try {
      if (stemState.separating) {
        el.exportStatus.textContent = 'Finishing AI Stem Separation before Export...';
        await waitForStemSeparation();
      }

      const fmt = state.exportFormat || 'wav16';
      const stemSel = state.exportStem || 'master';
      const lufsTarget = state.exportLufs || 'off';
      const base = (state.trackName || 'track').replace(/\.[^/.]+$/, '').replace(/[^\w\- ]+/g, '');
      const jobs = stemSel === 'all' ? ['master', 'vocal', 'beat'] : [stemSel];

      for (let j = 0; j < jobs.length; j++) {
        const mode = jobs[j];
        const tag = mode === 'master' ? 'Master' : (mode === 'vocal' ? 'Vocals' : 'Beat');
        el.exportStatus.textContent = `Rendering ${tag}${lufsTarget !== 'off' ? ` (${lufsTarget} LUFS)` : ''}...`;

        const rendered = await renderProcessedBuffers(mode, lufsTarget, (pct) => {
          const scaled = Math.round(((j + pct / 100) / jobs.length) * 95);
          el.exportBar.style.width = `${scaled}%`;
          el.exportPct.textContent = `${scaled}%`;
        });

        let blob;
        let ext = 'wav';
        if (fmt === 'mp3') {
          el.exportStatus.textContent = `Encoding ${tag} (320 kbps MP3)...`;
          try {
            blob = await encodeMp3320(rendered.left, rendered.right, rendered.sampleRate, (p) => {
              el.exportBar.style.width = `${p}%`;
              el.exportPct.textContent = `${p}%`;
            });
            ext = 'mp3';
          } catch (mp3Err) {
            console.warn('MP3 encoder fallback to 24-bit WAV:', mp3Err);
            showToast('MP3 encoder offline/unavailable — falling back to 24-bit WAV.', true);
            blob = encodeWav24TPDF(rendered.left, rendered.right, rendered.sampleRate);
          }
        } else if (fmt === 'wav24') {
          el.exportStatus.textContent = `Encoding ${tag} (24-bit TPDF WAV)...`;
          blob = encodeWav24TPDF(rendered.left, rendered.right, rendered.sampleRate);
        } else {
          el.exportStatus.textContent = `Encoding ${tag} (16-bit TPDF WAV)...`;
          blob = encodeWav16TPDF(rendered.left, rendered.right, rendered.sampleRate);
        }

        const lufsTag = lufsTarget !== 'off' ? `_${lufsTarget}LUFS` : '';
        triggerBlobDownload(blob, `${base}_InfiniteAudioLabs_${tag}${lufsTag}.${ext}`);
        if (j + 1 < jobs.length) await new Promise((r) => setTimeout(r, 250));
      }

      el.exportBar.style.width = '100%';
      el.exportPct.textContent = '100%';
      el.exportStatus.textContent = 'Export Complete!';
      showToast(`Exported ${jobs.length > 1 ? 'All Stems' : fmt.toUpperCase()}!`);
      setTimeout(() => el.exportProgress.classList.remove('visible'), 2000);
    } catch (err) {
      console.error(err);
      showToast('Export failed. Please try again.', true);
    } finally {
      isExporting = false;
      el.btnExport.disabled = !decodedBuffer;
      updateExportButtonLabel();
    }
  }

  // =========================================================================
  // 11. UI SYNC & EVENT LISTENERS
  // =========================================================================
  function updateExportButtonLabel() {
    if (!el.exportBtnLabel || isExporting) return;
    const fmt = state.exportFormat === 'wav24' ? '24-bit WAV' : (state.exportFormat === 'mp3' ? '320k MP3' : 'Studio WAV');
    const stemTag = state.exportStem === 'all' ? ' (Stems)' : '';
    el.exportBtnLabel.textContent = `Export ${fmt}${stemTag}`;
  }

  function updatePlayUI() {
    el.iconPlay.style.display = state.isPlaying ? 'none' : 'block';
    el.iconPause.style.display = state.isPlaying ? 'block' : 'none';
  }

  function syncUI() {
    el.sliderSpeed.value = state.speed.toFixed(2);
    el.sliderSpeed.style.setProperty('--val-p', ((state.speed - 0.50) / 1.50).toFixed(6));
    el.valSpeed.textContent = `${state.speed.toFixed(2)}x`;
    document.querySelectorAll('.speed-pill').forEach(btn => {
      btn.classList.toggle('active', Math.abs(parseFloat(btn.dataset.speed) - state.speed) < 0.005);
    });

    const isSplit = state.reverbMode === 'split';
    if (el.reverbCombinedWrap) el.reverbCombinedWrap.hidden = isSplit;
    if (el.reverbSplitWrap) el.reverbSplitWrap.hidden = !isSplit;
    if (el.reverbSplitNotice) el.reverbSplitNotice.hidden = !(isSplit && state.hasTrack && !stemState.ready);
    document.querySelectorAll('.reverb-mode-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.mode === state.reverbMode);
    });
    document.querySelectorAll('.reverb-profile-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.profile === state.reverbProfile);
    });

    el.sliderReverb.value = state.reverb;
    el.sliderReverb.style.setProperty('--val-p', (state.reverb / 100).toFixed(6));
    el.valReverb.textContent = isSplit ? `V${state.reverbVocal}% · B${state.reverbBeat}%` : `${state.reverb}%`;

    if (el.sliderReverbVocal && el.valReverbVocal) {
      el.sliderReverbVocal.value = state.reverbVocal;
      el.sliderReverbVocal.style.setProperty('--val-p', (state.reverbVocal / 100).toFixed(6));
      el.valReverbVocal.textContent = `${state.reverbVocal}%`;
    }
    if (el.sliderReverbBeat && el.valReverbBeat) {
      el.sliderReverbBeat.value = state.reverbBeat;
      el.sliderReverbBeat.style.setProperty('--val-p', (state.reverbBeat / 100).toFixed(6));
      el.valReverbBeat.textContent = `${state.reverbBeat}%`;
    }
    if (el.sliderPredelay && el.valPredelay) {
      el.sliderPredelay.value = state.reverbPreDelay;
      el.sliderPredelay.style.setProperty('--val-p', (state.reverbPreDelay / 80).toFixed(6));
      el.valPredelay.textContent = `${state.reverbPreDelay} ms`;
    }
    if (el.sliderDucking && el.valDucking) {
      el.sliderDucking.value = state.reverbDucking;
      el.sliderDucking.style.setProperty('--val-p', (state.reverbDucking / 100).toFixed(6));
      el.valDucking.textContent = `${state.reverbDucking}%`;
    }

    el.togglePitch.checked = state.pitchOn;
    el.pitchWrap.classList.toggle('pitch-disabled', !state.pitchOn);
    el.sliderPitch.value = state.pitchSemitones.toFixed(1);
    el.sliderPitch.style.setProperty('--val-p', ((state.pitchSemitones + 12.0) / 24.0).toFixed(6));
    el.valPitch.textContent = state.pitchOn
      ? `${state.pitchSemitones >= 0 ? '+' : ''}${state.pitchSemitones.toFixed(1)} st`
      : 'OFF';
    el.valPitch.classList.toggle('is-on', state.pitchOn);

    el.sliderBass.value = state.bass;
    el.sliderBass.style.setProperty('--val-p', (state.bass / 100).toFixed(6));
    el.valBass.textContent = `+${state.bass}%`;

    if (el.toggleLoudness && el.valLoudness) {
      el.toggleLoudness.checked = state.autoLoudness;
      el.valLoudness.textContent = state.autoLoudness ? 'ON' : 'OFF';
      el.valLoudness.classList.toggle('is-on', state.autoLoudness);
    }
    if (el.toggleSubMono && el.valSubMono) {
      el.toggleSubMono.checked = state.subMonoOn;
      el.valSubMono.textContent = state.subMonoOn ? 'ON' : 'OFF';
      el.valSubMono.classList.toggle('is-on', state.subMonoOn);
    }
    if (el.toggleDeclip && el.valDeclip) {
      el.toggleDeclip.checked = state.declipOn;
      el.valDeclip.textContent = state.declipOn ? 'ON' : 'OFF';
      el.valDeclip.classList.toggle('is-on', state.declipOn);
    }

    if (el.sliderBeat && el.valBeat) {
      el.sliderBeat.value = state.beatIntensity;
      el.sliderBeat.style.setProperty('--val-p', (state.beatIntensity / 200).toFixed(6));
      el.valBeat.textContent = `${state.beatIntensity}%`;
    }
    if (el.sliderVocal && el.valVocal) {
      el.sliderVocal.value = state.vocalIntensity;
      el.sliderVocal.style.setProperty('--val-p', (state.vocalIntensity / 200).toFixed(6));
      el.valVocal.textContent = `${state.vocalIntensity}%`;
    }
    if (el.sliderSmooth && el.valSmooth) {
      el.sliderSmooth.value = state.hfSmooth;
      el.sliderSmooth.style.setProperty('--val-p', (state.hfSmooth / 100).toFixed(6));
      el.valSmooth.textContent = `${state.hfSmooth}%`;
    }

    el.sliderVolume.value = state.volume;
    el.sliderVolume.style.setProperty('--val-p', (state.volume / 150).toFixed(6));
    el.valVolume.textContent = `${state.volume}%`;

    el.btnLoop.textContent = `Loop: ${state.loop ? 'On' : 'Off'}`;
    el.btnLoop.classList.toggle('btn-active', state.loop);

    if (el.btnAbCompare) {
      el.btnAbCompare.textContent = state.abCompare ? 'A/B: Original (Matched)' : 'A/B: Processed';
      el.btnAbCompare.classList.toggle('btn-active', state.abCompare);
    }

    document.querySelectorAll('.preset-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.preset === state.activePreset);
    });
    document.querySelectorAll('.export-fmt-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.format === state.exportFormat);
    });
    document.querySelectorAll('.export-stem-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.stem === state.exportStem);
    });
    document.querySelectorAll('.export-lufs-pill').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.lufs === state.exportLufs);
    });
    updateExportButtonLabel();

    applyDSP();
    saveTabUiState(true);
  }

  // Upload & Drag-Drop
  const openPicker = () => el.fileInput.click();
  el.dropzone.addEventListener('click', (e) => {
    if (e.target.closest('button')) return;
    openPicker();
  });
  el.btnBrowse.addEventListener('click', openPicker);
  el.btnChangeTrack.addEventListener('click', openPicker);
  el.btnChangeHeader.addEventListener('click', openPicker);
  el.fileInput.addEventListener('change', (e) => {
    if (e.target.files?.[0]) handleFileUpload(e.target.files[0]);
  });

  ['dragenter', 'dragover'].forEach(ev => el.dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    el.dropzone.classList.add('drag-over');
  }));
  ['dragleave', 'drop'].forEach(ev => el.dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove('drag-over');
  }));
  el.dropzone.addEventListener('drop', (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) handleFileUpload(f);
  });

  // Transport
  el.btnPlay.addEventListener('click', () => {
    if (!state.hasTrack) return;
    if (state.isPlaying) pausePlayback();
    else startPlayback(state.currentSample);
  });
  el.btnSkipBack.addEventListener('click', () => skipBySeconds(-5));
  el.btnSkipFwd.addEventListener('click', () => skipBySeconds(5));
  el.btnLoop.addEventListener('click', () => {
    state.loop = !state.loop;
    if (fbSource) fbSource.loop = state.loop;
    if (fbBeatSource) fbBeatSource.loop = state.loop;
    if (fbVocalSource) fbVocalSource.loop = state.loop;
    syncUI();
  });
  el.btnExport.addEventListener('click', exportStudioWav);
  if (el.btnExportOptions && el.exportOptionsPanel) {
    el.btnExportOptions.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = el.exportOptionsPanel.hidden;
      el.exportOptionsPanel.hidden = !willOpen;
      el.btnExportOptions.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
    });
    document.addEventListener('click', (e) => {
      if (!el.exportOptionsPanel.hidden && !e.target.closest('.export-action-group')) {
        el.exportOptionsPanel.hidden = true;
        el.btnExportOptions.setAttribute('aria-expanded', 'false');
      }
    });
  }
  document.querySelectorAll('.export-fmt-pill').forEach(btn => {
    btn.addEventListener('click', () => { state.exportFormat = btn.dataset.format || 'wav16'; syncUI(); });
  });
  document.querySelectorAll('.export-stem-pill').forEach(btn => {
    btn.addEventListener('click', () => { state.exportStem = btn.dataset.stem || 'master'; syncUI(); });
  });
  document.querySelectorAll('.export-lufs-pill').forEach(btn => {
    btn.addEventListener('click', () => { state.exportLufs = btn.dataset.lufs || 'off'; syncUI(); });
  });
  if (el.btnAbCompare) {
    el.btnAbCompare.addEventListener('click', () => {
      if (!state.hasTrack) return;
      state.abCompare = !state.abCompare;
      syncUI();
    });
  }
  document.querySelectorAll('.preset-pill').forEach(btn => {
    btn.addEventListener('click', () => { applyPreset(btn.dataset.preset); });
  });

  // Waveform Seeking (Click + Drag)
  function scrubFromClientX(clientX) {
    if (!decodedBuffer) return;
    const rect = el.waveCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    seekToFraction(frac);
  }

  el.waveCanvas.addEventListener('mousedown', (e) => {
    if (!decodedBuffer) return;
    isScrubbing = true;
    scrubFromClientX(e.clientX);
  });
  window.addEventListener('mousemove', (e) => {
    if (isScrubbing) scrubFromClientX(e.clientX);
  });
  window.addEventListener('mouseup', () => { isScrubbing = false; });

  el.waveCanvas.addEventListener('mousemove', (e) => {
    if (!decodedBuffer) return;
    const rect = el.waveCanvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    el.hoverTime.textContent = formatTime((x / rect.width) * (decodedBuffer.duration / state.speed));
    el.hoverTime.style.left = `${x}px`;
    el.hoverTime.style.display = 'block';
  });
  el.waveCanvas.addEventListener('mouseleave', () => { el.hoverTime.style.display = 'none'; });

  el.waveCanvas.addEventListener('touchstart', (e) => {
    if (!decodedBuffer || !e.touches[0]) return;
    isScrubbing = true;
    scrubFromClientX(e.touches[0].clientX);
  }, { passive: true });
  el.waveCanvas.addEventListener('touchmove', (e) => {
    if (isScrubbing && e.touches[0]) scrubFromClientX(e.touches[0].clientX);
  }, { passive: true });
  el.waveCanvas.addEventListener('touchend', () => { isScrubbing = false; });

  // Studio Controls (any manual tweak clears active preset badge cleanly)
  const onControlTweak = () => { clearActivePreset(); syncUI(); };
  el.sliderSpeed.addEventListener('input', (e) => { state.speed = parseFloat(e.target.value); onControlTweak(); });
  el.sliderSpeed.addEventListener('dblclick', () => { state.speed = 1.00; onControlTweak(); });
  document.querySelectorAll('.speed-pill').forEach(btn => {
    btn.addEventListener('click', () => { state.speed = parseFloat(btn.dataset.speed); onControlTweak(); });
  });

  el.sliderReverb.addEventListener('input', (e) => { state.reverb = parseInt(e.target.value, 10); onControlTweak(); });
  el.sliderReverb.addEventListener('dblclick', () => { state.reverb = 0; onControlTweak(); });
  document.querySelectorAll('.reverb-mode-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      state.reverbMode = btn.dataset.mode === 'split' ? 'split' : 'combined';
      onControlTweak();
    });
  });
  document.querySelectorAll('.reverb-profile-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      const prof = btn.dataset.profile;
      if (REVERB_PROFILE_DEFAULTS[prof] !== undefined) {
        state.reverbProfile = prof;
        state.reverbPreDelay = REVERB_PROFILE_DEFAULTS[prof];
        onControlTweak();
      }
    });
  });
  if (el.sliderReverbVocal) {
    el.sliderReverbVocal.addEventListener('input', (e) => { state.reverbVocal = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderReverbVocal.addEventListener('dblclick', () => { state.reverbVocal = 0; onControlTweak(); });
  }
  if (el.sliderReverbBeat) {
    el.sliderReverbBeat.addEventListener('input', (e) => { state.reverbBeat = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderReverbBeat.addEventListener('dblclick', () => { state.reverbBeat = 0; onControlTweak(); });
  }
  if (el.sliderPredelay) {
    el.sliderPredelay.addEventListener('input', (e) => { state.reverbPreDelay = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderPredelay.addEventListener('dblclick', () => { state.reverbPreDelay = REVERB_PROFILE_DEFAULTS[state.reverbProfile] ?? 26; onControlTweak(); });
  }
  if (el.sliderDucking) {
    el.sliderDucking.addEventListener('input', (e) => { state.reverbDucking = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderDucking.addEventListener('dblclick', () => { state.reverbDucking = 35; onControlTweak(); });
  }

  el.togglePitch.addEventListener('change', (e) => { state.pitchOn = e.target.checked; onControlTweak(); });
  el.sliderPitch.addEventListener('input', (e) => { state.pitchSemitones = parseFloat(e.target.value); onControlTweak(); });
  el.sliderPitch.addEventListener('dblclick', () => { state.pitchSemitones = 0.0; onControlTweak(); });
  el.btnPitchZero.addEventListener('click', () => { state.pitchSemitones = 0.0; onControlTweak(); });

  el.sliderBass.addEventListener('input', (e) => { setBassBoost(parseInt(e.target.value, 10)); });
  el.sliderBass.addEventListener('dblclick', () => { setBassBoost(0); });

  if (el.toggleLoudness) {
    el.toggleLoudness.addEventListener('change', (e) => { state.autoLoudness = e.target.checked; onControlTweak(); });
  }
  if (el.toggleSubMono) {
    el.toggleSubMono.addEventListener('change', (e) => { state.subMonoOn = e.target.checked; onControlTweak(); });
  }
  if (el.toggleDeclip) {
    el.toggleDeclip.addEventListener('change', (e) => { state.declipOn = e.target.checked; onControlTweak(); });
  }

  if (el.sliderBeat) {
    el.sliderBeat.addEventListener('input', (e) => { state.beatIntensity = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderBeat.addEventListener('dblclick', () => { state.beatIntensity = 100; onControlTweak(); });
  }
  if (el.btnBeatReset) {
    el.btnBeatReset.addEventListener('click', () => { state.beatIntensity = 100; onControlTweak(); });
  }

  if (el.sliderVocal) {
    el.sliderVocal.addEventListener('input', (e) => { state.vocalIntensity = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderVocal.addEventListener('dblclick', () => { state.vocalIntensity = 100; onControlTweak(); });
  }
  if (el.btnVocalReset) {
    el.btnVocalReset.addEventListener('click', () => { state.vocalIntensity = 100; onControlTweak(); });
  }

  if (el.sliderSmooth) {
    el.sliderSmooth.addEventListener('input', (e) => { state.hfSmooth = parseInt(e.target.value, 10); onControlTweak(); });
    el.sliderSmooth.addEventListener('dblclick', () => { state.hfSmooth = 0; onControlTweak(); });
  }

  el.sliderVolume.addEventListener('input', (e) => { state.volume = parseInt(e.target.value, 10); onControlTweak(); });
  el.sliderVolume.addEventListener('dblclick', () => { state.volume = 100; onControlTweak(); });

  // Clickable scale ticks snap directly to their exact value
  document.querySelectorAll('.scale-tick').forEach(tick => {
    tick.addEventListener('click', () => {
      const target = tick.dataset.target;
      const val = parseFloat(tick.dataset.value);
      if (target === 'speed') state.speed = val;
      else if (target === 'reverb') state.reverb = val;
      else if (target === 'pitch') {
        if (!state.pitchOn) return;
        state.pitchSemitones = val;
      }
      else if (target === 'bass') { setBassBoost(val); return; }
      else if (target === 'beat') state.beatIntensity = val;
      else if (target === 'vocal') state.vocalIntensity = val;
      else if (target === 'smooth') state.hfSmooth = val;
      else if (target === 'volume') state.volume = val;
      onControlTweak();
    });
  });

  el.btnReset.addEventListener('click', () => {
    applyDefaultControls();
    syncUI();
    showToast('All controls reset.');
  });

  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'BUTTON'].includes(document.activeElement.tagName)) return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (state.hasTrack) el.btnPlay.click();
    } else if (e.code === 'KeyB' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (state.hasTrack && el.btnAbCompare) {
        e.preventDefault();
        el.btnAbCompare.click();
      }
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      saveTabUiState(true);
    } else if (document.visibilityState === 'visible') {
      if (audioCtx && (audioCtx.state === 'suspended' || audioCtx.state === 'interrupted')) {
        audioCtx.resume().then(() => {
          if (state.isPlaying && audioCtx.state !== 'running') {
            state.isPlaying = false;
            updatePlayUI();
          }
        }).catch(() => {
          if (state.isPlaying) {
            state.isPlaying = false;
            updatePlayUI();
          }
        });
      }
      if (state.hasTrack) {
        updatePlayUI();
        resizeCanvases();
      }
    }
  });
  window.addEventListener('pagehide', () => saveTabUiState(true));
  ['pointerdown', 'keydown'].forEach((ev) => {
    window.addEventListener(ev, () => {
      if (audioCtx && (audioCtx.state === 'suspended' || audioCtx.state === 'interrupted')) {
        audioCtx.resume().catch(() => {});
      }
    }, { passive: true });
  });

  window.addEventListener('resize', resizeCanvases);
  window.onload = () => {
    resizeCanvases();
    syncUI();
    restoreTabSessionIfActive();
    requestAnimationFrame(renderLoop);
  };
})();