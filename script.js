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
        const y = this.b0 * x + this.z1L;
        this.z1L = this.b1 * x - this.a1 * y + this.z2L;
        this.z2L = this.b2 * x - this.a2 * y;
        return y;
      }

      procR(x) {
        const y = this.b0 * x + this.z1R;
        this.z1R = this.b1 * x - this.a1 * y + this.z2R;
        this.z2R = this.b2 * x - this.a2 * y;
        return y;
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
        this.stemBlend = immediate ? 1.0 : 0.0;
      }

      sampleMixL(idx) {
        const orig = this.srcL[idx];
        if (!this.hasStems || this.stemBlend <= 0.0001) return orig;
        const mixed = this.beatL[idx] * this.beatGainSmooth + this.vocalL[idx] * this.vocalGainSmooth;
        return this.stemBlend >= 0.9999 ? mixed : orig + (mixed - orig) * this.stemBlend;
      }

      sampleMixR(idx) {
        const orig = this.srcR[idx];
        if (!this.hasStems || this.stemBlend <= 0.0001) return orig;
        const mixed = this.beatR[idx] * this.beatGainSmooth + this.vocalR[idx] * this.vocalGainSmooth;
        return this.stemBlend >= 0.9999 ? mixed : orig + (mixed - orig) * this.stemBlend;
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

    let ort = null;
    let cachedSession = null;
    let cachedModelMeta = null;
    let activeProvider = 'WASM';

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
        this.dftRe = new Float64Array(15 * 15);
        this.dftIm = new Float64Array(15 * 15);
        for (let k = 0; k < 15; k++) {
          for (let n = 0; n < 15; n++) {
            const a = (-2 * Math.PI * k * n) / 15;
            this.dftRe[k * 15 + n] = Math.cos(a);
            this.dftIm[k * 15 + n] = Math.sin(a);
          }
        }
        this.subRe = new Float64Array(15 * 512);
        this.subIm = new Float64Array(15 * 512);
        this.bRe = new Float64Array(512);
        this.bIm = new Float64Array(512);
      }

      fft512(re, im, sign) {
        const bitRev = this.bitRev;
        for (let i = 0; i < 512; i++) {
          const j = bitRev[i];
          if (j > i) {
            let tr = re[i]; re[i] = re[j]; re[j] = tr;
            let ti = im[i]; im[i] = im[j]; im[j] = ti;
          }
        }
        const cos = this.cos512, sin = this.sin512;
        for (let size = 2; size <= 512; size <<= 1) {
          const half = size >> 1;
          const step = 512 / size;
          for (let start = 0; start < 512; start += size) {
            for (let k = 0; k < half; k++) {
              const wr = cos[k * step];
              const wi = sign * sin[k * step];
              const i0 = start + k, i1 = i0 + half;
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
        const bRe = this.bRe, bIm = this.bIm;
        const dftRe = this.dftRe, dftIm = this.dftIm;
        const twRe = this.twRe, twIm = this.twIm;

        for (let n2 = 0; n2 < 512; n2++) {
          for (let k1 = 0; k1 < 15; k1++) {
            let sr = 0, si = 0;
            const row = k1 * 15;
            for (let n1 = 0; n1 < 15; n1++) {
              const idx = n1 * 512 + n2;
              const xr = re[idx], xi = im[idx];
              const dr = dftRe[row + n1];
              const di = sign * dftIm[row + n1];
              sr += xr * dr - xi * di;
              si += xr * di + xi * dr;
            }
            const tIdx = k1 * 512 + n2;
            const wr = twRe[tIdx], wi = sign * twIm[tIdx];
            subRe[tIdx] = sr * wr - si * wi;
            subIm[tIdx] = sr * wi + si * wr;
          }
        }

        for (let k1 = 0; k1 < 15; k1++) {
          const off = k1 * 512;
          for (let n2 = 0; n2 < 512; n2++) {
            bRe[n2] = subRe[off + n2];
            bIm[n2] = subIm[off + n2];
          }
          this.fft512(bRe, bIm, sign);
          for (let k2 = 0; k2 < 512; k2++) {
            const outIdx = k2 * 15 + k1;
            re[outIdx] = bRe[k2];
            im[outIdx] = bIm[k2];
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

    // Fast 1024-phase x 12-tap Blackman-windowed Sinc resampler (zero trig in inner loop)
    const RESAMP_PHASES = 1024;
    const RESAMP_TAPS = 12;
    const RESAMP_HALF = RESAMP_TAPS >> 1;
    function buildResampleTable(cutoff) {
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

    async function ensureSession(jobId) {
      if (!ort) {
        self.postMessage({ type: 'progress', jobId, phase: 'init', pct: 2, detail: 'Loading ONNX Runtime Web...' });
        try {
          ort = await import(ORT_BASE + 'ort.all.min.mjs');
          ort.env.wasm.wasmPaths = ORT_BASE;
          ort.env.wasm.proxy = false;
          ort.env.wasm.numThreads = (typeof self !== 'undefined' && self.crossOriginIsolated) ? Math.min(4, (navigator.hardwareConcurrency || 2)) : 1;
        } catch (ortErr) {
          throw new Error('ORT load failed: ' + (ortErr && ortErr.message ? ortErr.message : String(ortErr)));
        }
      }
      if (cachedSession) return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };

      let hasWebGPU = false;
      if (typeof navigator !== 'undefined' && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          hasWebGPU = Boolean(adapter);
        } catch (_) {}
      }

      let lastErr = null;
      for (let i = 0; i < MODEL_CANDIDATES.length; i++) {
        const candidate = MODEL_CANDIDATES[i];
        try {
          let modelBuf = await fetchModelWithProgress(candidate, jobId);
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'init',
            pct: 5,
            detail: 'Initializing Neural Engine (' + (hasWebGPU ? 'WebGPU' : 'WASM') + ')...'
          });
          let bytes = new Uint8Array(modelBuf);
          modelBuf = null;

          if (hasWebGPU) {
            try {
              cachedSession = await ort.InferenceSession.create(bytes, {
                executionProviders: ['webgpu'],
                graphOptimizationLevel: 'all'
              });
              bytes = null;
              activeProvider = 'WebGPU';
              cachedModelMeta = candidate;
              return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };
            } catch (gpuErr) {
              console.warn('[NeuralStemWorker] WebGPU init failed, falling back to WASM:', gpuErr);
            }
          }
          cachedSession = await ort.InferenceSession.create(bytes, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all'
          });
          bytes = null;
          activeProvider = 'WASM';
          cachedModelMeta = candidate;
          return { session: cachedSession, meta: cachedModelMeta, provider: activeProvider };
        } catch (err) {
          lastErr = err;
          console.warn('[NeuralStemWorker] Candidate failed:', candidate.name, err);
        }
      }
      throw lastErr || new Error('Failed to load neural vocal separation model');
    }

    // Center=True STFT & iSTFT matching PyTorch/UVR MDX-Net exactly
    const padL = new Float32Array(PAD_LEN);
    const padR = new Float32Array(PAD_LEN);
    const fftRe = new Float64Array(N_FFT);
    const fftIm = new Float64Array(N_FFT);
    const outPadL = new Float64Array(PAD_LEN);
    const outPadR = new Float64Array(PAD_LEN);
    const winNorm = new Float64Array(PAD_LEN);
    const inputTensorBuf = new Float32Array(4 * DIM_F * DIM_T);

    function computeChunkSTFT(mixL, mixR, startOffset) {
      const len = mixL.length;
      const segL = new Float32Array(CHUNK_SAMPLES);
      const segR = new Float32Array(CHUNK_SAMPLES);
      const avail = Math.min(CHUNK_SAMPLES, Math.max(0, len - startOffset));
      if (avail > 0) {
        segL.set(mixL.subarray(startOffset, startOffset + avail), 0);
        segR.set(mixR.subarray(startOffset, startOffset + avail), 0);
      }

      padL.fill(0);
      padR.fill(0);
      padL.set(segL, TRIM);
      padR.set(segR, TRIM);
      for (let i = 0; i < TRIM; i++) {
        padL[TRIM - 1 - i] = segL[i + 1];
        padR[TRIM - 1 - i] = segR[i + 1];
        padL[TRIM + CHUNK_SAMPLES + i] = segL[CHUNK_SAMPLES - 2 - i];
        padR[TRIM + CHUNK_SAMPLES + i] = segR[CHUNK_SAMPLES - 2 - i];
      }

      const p0 = 0, p1 = DIM_F * DIM_T, p2 = 2 * DIM_F * DIM_T, p3 = 3 * DIM_F * DIM_T;
      for (let t = 0; t < DIM_T; t++) {
        const off = t * HOP;
        for (let i = 0; i < N_FFT; i++) {
          const w = hannN[i];
          fftRe[i] = padL[off + i] * w;
          fftIm[i] = padR[off + i] * w;
        }
        fft.transform(fftRe, fftIm, false);
        // Zero lowest 3 bins (k < 3) matching UVR run_model: spek[:, :, :3, :] *= 0
        for (let k = 0; k < 3; k++) {
          const idx = k * DIM_T + t;
          inputTensorBuf[p0 + idx] = 0;
          inputTensorBuf[p1 + idx] = 0;
          inputTensorBuf[p2 + idx] = 0;
          inputTensorBuf[p3 + idx] = 0;
        }
        for (let k = 3; k < DIM_F; k++) {
          const mk = N_FFT - k;
          const zkr = fftRe[k], zki = fftIm[k];
          const zmr = fftRe[mk], zmi = fftIm[mk];
          const idx = k * DIM_T + t;
          inputTensorBuf[p0 + idx] = 0.5 * (zkr + zmr);
          inputTensorBuf[p1 + idx] = 0.5 * (zki - zmi);
          inputTensorBuf[p2 + idx] = 0.5 * (zki + zmi);
          inputTensorBuf[p3 + idx] = 0.5 * (zmr - zkr);
        }
      }
      return inputTensorBuf;
    }

    function computeChunkISTFT(specOut, outChunkL, outChunkR) {
      outPadL.fill(0);
      outPadR.fill(0);
      winNorm.fill(0);

      const p0 = 0, p1 = DIM_F * DIM_T, p2 = 2 * DIM_F * DIM_T, p3 = 3 * DIM_F * DIM_T;
      for (let t = 0; t < DIM_T; t++) {
        fftRe.fill(0);
        fftIm.fill(0);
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

    let currentJobId = 0;

    self.onmessage = async (e) => {
      const msg = e.data;
      if (!msg || msg.type !== 'separate') return;
      const jobId = msg.jobId;
      currentJobId = jobId;

      try {
        const { session, meta, provider } = await ensureSession(jobId);
        if (jobId !== currentJobId) return;

        const origRate = msg.sampleRate;
        const origLen = msg.left.length;

        self.postMessage({ type: 'progress', jobId, phase: 'separate', pct: 2, detail: 'Preparing 44.1 kHz Stereo Audio (' + provider + ')...' });

        const target44kLen = origRate === TARGET_SR ? origLen : Math.max(1, Math.round(origLen * (TARGET_SR / origRate)));
        const mix44L = resampleSinc(msg.left, origRate, TARGET_SR, target44kLen);
        const mix44R = resampleSinc(msg.right, origRate, TARGET_SR, target44kLen);

        // Peak normalization around inference to prevent internal saturation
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

        // Pad start & end by TRIM (3840) and step with 50% Hann overlap-add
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

        // Use 50% overlap on fast WebGPU; on slower CPU WASM use UVR default stride (CHUNK_SAMPLES - N_FFT) for 2x speed with 174 ms Hann crossfade
        const step = activeProvider === 'WebGPU' ? Math.floor(CHUNK_SAMPLES * 0.5) : (CHUNK_SAMPLES - N_FFT);
        const starts = [];
        for (let s = 0; s < paddedLen; s += step) {
          if (s + CHUNK_SAMPLES >= paddedLen) {
            starts.push(Math.max(0, paddedLen - CHUNK_SAMPLES));
            break;
          }
          starts.push(s);
        }
        if (starts.length === 0) starts.push(0);

        const inName = session.inputNames[0];
        const outName = session.outputNames[0];

        for (let idx = 0; idx < starts.length; idx++) {
          if (jobId !== currentJobId) return;
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'separate',
            pct: Math.max(3, Math.round((idx / starts.length) * 94) + 2),
            detail: 'Separating Vocals & Beat: Chunk ' + (idx + 1) + '/' + starts.length + ' (' + activeProvider + ')'
          });

          const start = starts[idx];
          const specIn = computeChunkSTFT(paddedMixL, paddedMixR, start);
          const tensor = new ort.Tensor('float32', specIn, [1, 4, DIM_F, DIM_T]);
          let outMap;
          try {
            outMap = await cachedSession.run({ [inName]: tensor });
          } catch (runErr) {
            if (activeProvider === 'WebGPU') {
              console.warn('[NeuralStemWorker] WebGPU inference error, switching to WASM:', runErr);
              try { if (typeof cachedSession.release === 'function') await cachedSession.release(); } catch (_) {}
              const modelBuf = await fetchModelWithProgress(meta, jobId);
              cachedSession = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'all'
              });
              activeProvider = 'WASM';
              outMap = await cachedSession.run({ [cachedSession.inputNames[0]]: tensor });
            } else {
              throw runErr;
            }
          }

          const outData = outMap[outName].data;
          computeChunkISTFT(outData, chunkOutL, chunkOutR);
          try { if (typeof outMap[outName].dispose === 'function') outMap[outName].dispose(); } catch (_) {}

          for (let i = 0; i < CHUNK_SAMPLES; i++) {
            const p = start + i;
            if (p < paddedLen) {
              const w = chunkHann[i];
              accL[p] += chunkOutL[i] * w;
              accR[p] += chunkOutR[i] * w;
              div[p] += w;
            }
          }

          const pct = Math.min(96, Math.round(((idx + 1) / starts.length) * 94) + 2);
          self.postMessage({
            type: 'progress',
            jobId,
            phase: 'separate',
            pct,
            detail: 'Separating Vocals & Beat: ' + pct + '% (' + activeProvider + ')'
          });
        }

        const invNorm = normScale < 1.0 ? (1.0 / normScale) : 1.0;
        const postScale = meta.compensate * invNorm;
        const voc44L = new Float32Array(target44kLen);
        const voc44R = new Float32Array(target44kLen);
        for (let i = 0; i < target44kLen; i++) {
          const p = TRIM + i;
          const d = div[p];
          voc44L[i] = d > 1e-6 ? ((accL[p] / d) * postScale) : 0.0;
          voc44R[i] = d > 1e-6 ? ((accR[p] / d) * postScale) : 0.0;
        }

        const vocalL = resampleSinc(voc44L, TARGET_SR, origRate, origLen);
        const vocalR = resampleSinc(voc44R, TARGET_SR, origRate, origLen);

        self.postMessage(
          {
            type: 'done',
            jobId,
            vocalL,
            vocalR,
            modelName: meta.name,
            provider: activeProvider
          },
          [vocalL.buffer, vocalR.buffer]
        );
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

  // --- Engine 4: Built-In 3D Spatial + Lo-Fi Dattorro Reverb ---
  const DATTORRO_CORE_SRC = `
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

        this.preLen = Math.max(1, Math.round(0.026 * this.sr));
        this.preL = makeLine(this.preLen);
        this.preR = makeLine(this.preLen);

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

        this.lfoL = 0;
        this.lfoR = Math.PI * 0.5;
        this.orbitPhase = 0;
        this.lfoIncL = (2.0 * Math.PI * 0.41) / this.sr;
        this.lfoIncR = (2.0 * Math.PI * 0.59) / this.sr;
        this.orbitInc = (2.0 * Math.PI * 0.14) / this.sr;

        this.mixSmooth = 0.0;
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

      processBlock(inL, inR, outL, outR, targetMix) {
        const len = outL.length;
        if (targetMix <= 0.0005 && this.mixSmooth <= 0.0005) {
          for (let i = 0; i < len; i++) {
            outL[i] = inL[i];
            outR[i] = inR[i];
          }
          return;
        }

        const hpC = this.hpCoef;
        const dcC = this.dcCoef;
        const lowC = this.lowMonoCoef;

        for (let i = 0; i < len; i++) {
          this.mixSmooth += 0.002 * (targetMix - this.mixSmooth);
          const m = this.mixSmooth;
          const dryL = inL[i];
          const dryR = inR[i];

          const hL = dryL - this.hpXL + hpC * this.hpYL;
          this.hpXL = dryL; this.hpYL = hL;
          const hR = dryR - this.hpXR + hpC * this.hpYR;
          this.hpXR = dryR; this.hpYR = hR;

          const pL = this.readTap(this.preL, this.preLen);
          const pR = this.readTap(this.preR, this.preLen);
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

          const bwHz = 3800.0 - 1400.0 * m;
          const bwCoef = 1.0 - Math.exp(-2.0 * Math.PI * bwHz / this.sr);
          const monoIn = 0.5 * (pL + pR);
          this.bwState += bwCoef * (monoIn - this.bwState);
          let diff = this.bwState;

          diff = this.allpass(this.inAp[0], this.inApLen[0], this.inApGain[0], diff);
          diff = this.allpass(this.inAp[1], this.inApLen[1], this.inApGain[1], diff);
          diff = this.allpass(this.inAp[2], this.inApLen[2], this.inApGain[2], diff);
          diff = this.allpass(this.inAp[3], this.inApLen[3], this.inApGain[3], diff);

          this.lfoL += this.lfoIncL; if (this.lfoL >= 6.283185307) this.lfoL -= 6.283185307;
          this.lfoR += this.lfoIncR; if (this.lfoR >= 6.283185307) this.lfoR -= 6.283185307;
          this.orbitPhase += this.orbitInc; if (this.orbitPhase >= 6.283185307) this.orbitPhase -= 6.283185307;

          const decay = 0.60 + 0.29 * m;
          const damp = 0.24 + 0.30 * m;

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

          this.tankL = Math.abs(yL) > 1e-18 ? yL : 0.0;
          this.tankR = Math.abs(yR) > 1e-18 ? yR : 0.0;

          const tailL = 0.62 * (
            this.readTap(this.delR1, this.tapsL.r1a) + this.readTap(this.delR1, this.tapsL.r1b) -
            this.readTap(this.apR2, this.tapsL.apR2) + this.readTap(this.delR2, this.tapsL.r2) -
            this.readTap(this.delL1, this.tapsL.l1) - this.readTap(this.apL2, this.tapsL.apL2) -
            this.readTap(this.delL2, this.tapsL.l2)
          ) + this.headShadowL * 0.55;

          const tailR = 0.62 * (
            this.readTap(this.delL1, this.tapsR.l1a) + this.readTap(this.delL1, this.tapsR.l1b) -
            this.readTap(this.apL2, this.tapsR.apL2) + this.readTap(this.delL2, this.tapsR.l2) -
            this.readTap(this.delR1, this.tapsR.r1) - this.readTap(this.apR2, this.tapsR.apR2) -
            this.readTap(this.delR2, this.tapsR.r2)
          ) + this.headShadowR * 0.55;

          const mid = 0.5 * (tailL + tailR);
          const side = 0.5 * (tailL - tailR);
          this.sideLow += lowC * (side - this.sideLow);
          const sideHigh = side - this.sideLow;
          const width = 1.15 + 0.50 * m;
          const orbit = 0.10 * Math.sin(this.orbitPhase);
          const wL = (mid * 0.85 + sideHigh * width + this.sideLow * 0.5) * (1.0 + orbit);
          const wR = (mid * 0.85 - sideHigh * width - this.sideLow * 0.5) * (1.0 - orbit);

          const wetGain = Math.pow(m, 0.82) * 1.15;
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

  // --- Engine 6: 5ms Sliding-Window Lookahead True-Peak Brickwall Limiter ---
  const LIMITER_CORE_SRC = `
    class LookaheadLimiterCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        this.ceiling = 0.985; // Brickwall ceiling before final 0.95 master gain -> <= -0.45 dBFS true peak
        this.lookahead = Math.max(1, Math.round(0.005 * this.sr)); // 5ms exact lookahead
        let size = 64;
        while (size < this.lookahead + 32) size <<= 1;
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

        for (let i = 0; i < len; i++) {
          this.volSmooth += vC * (targetVolGain - this.volSmooth);
          const sL = inL[i] * this.volSmooth;
          const sR = inR[i] * this.volSmooth;

          // Estimate 4x inter-sample true peak
          const tpL = this.truePeak4x(this.hL0, this.hL1, this.hL2, sL);
          const tpR = this.truePeak4x(this.hR0, this.hR1, this.hR2, sR);
          this.hL0 = this.hL1; this.hL1 = this.hL2; this.hL2 = sL;
          this.hR0 = this.hR1; this.hR1 = this.hR2; this.hR2 = sR;
          const curPeak = tpL > tpR ? tpL : tpR;

          // Push into O(1) sliding-window lookahead max deque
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

          this.bufL[this.wp] = sL;
          this.bufR[this.wp] = sR;
          const rp = (this.wp - la) & mask;
          const dL = this.bufL[rp];
          const dR = this.bufR[rp];
          this.wp = (this.wp + 1) & mask;

          const desiredGain = winPeak > ceil ? (ceil / winPeak) : 1.0;
          if (desiredGain < this.gain) {
            this.gain = atk * this.gain + (1.0 - atk) * desiredGain;
          } else {
            this.gain = rel * this.gain + (1.0 - rel) * desiredGain;
            if (this.gain > 0.99999) this.gain = 1.0;
          }

          const dPeak = Math.max(Math.abs(dL), Math.abs(dR));
          const appliedGain = (dPeak * this.gain > ceil) ? (ceil / dPeak) : this.gain;

          const oL = this.hardBrickwall(dL * appliedGain, ceil);
          const oR = this.hardBrickwall(dR * appliedGain, ceil);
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

  // Instantiate the exact same DSP cores on main thread for Offline WAV Export
  const BiquadDF2T = new Function(`${BIQUAD_DF2T_SRC}; return BiquadDF2T;`)();
  const PhaseLockedStretchCore = new Function(`${PHASE_LOCKED_CORE_SRC}; return PhaseLockedStretchCore;`)();
  const AiryBassAddonCore = new Function(`${AIRY_BASS_CORE_SRC}; return AiryBassAddonCore;`)();
  const VelvetSubSynthCore = new Function(`${VELVET_SUB_SYNTH_CORE_SRC}; return VelvetSubSynthCore;`)();
  const Dattorro3DLoFiCore = new Function(`${DATTORRO_CORE_SRC}; return Dattorro3DLoFiCore;`)();
  const HighFreqSmoothnessCore = new Function(`${HF_SMOOTHNESS_CORE_SRC}; return HighFreqSmoothnessCore;`)();
  const SoftKneeCompressorCore = new Function(`${SOFT_KNEE_COMP_CORE_SRC}; return SoftKneeCompressorCore;`)();
  const LookaheadLimiterCore = new Function(`${LIMITER_CORE_SRC}; return LookaheadLimiterCore;`)();

  // =========================================================================
  // 2. INLINE AUDIOWORKLET BLOB URLS
  // =========================================================================
  const STEM_WORKER_URL = URL.createObjectURL(new Blob([STEM_WORKER_SRC], { type: 'application/javascript' }));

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
        this.reportInterval = Math.max(256, Math.round(sampleRate / 30));
        this.reportCount = 0;

        this.port.onmessage = (e) => {
          const d = e.data;
          if (d.type === 'load') {
            this.core.loadBuffers(d.left, d.right);
          } else if (d.type === 'loadStems') {
            this.core.loadStems(d.beatL, d.beatR, d.vocalL, d.vocalR, Boolean(d.immediate));
          } else if (d.type === 'play') {
            if (typeof d.pos === 'number') this.core.seek(d.pos);
            this.core.playing = true;
            this.core.stopping = false;
          } else if (d.type === 'pause') {
            this.core.stopping = true;
          } else if (d.type === 'seek') {
            this.core.seek(d.pos);
          } else if (d.type === 'params') {
            if (typeof d.speed === 'number') this.core.speed = d.speed;
            if (typeof d.pitchOn === 'boolean') this.core.pitchOn = d.pitchOn;
            if (typeof d.pitchSemitones === 'number') this.core.pitchSemitones = d.pitchSemitones;
            if (typeof d.loop === 'boolean') this.core.loop = d.loop;
          }
        };
      }

      process(inputs, outputs, parameters) {
        const out = outputs[0];
        if (!out || out.length < 2) return true;
        this.core.targetBeatGain = parameters.beatGain[0];
        this.core.targetVocalGain = parameters.vocalGain[0];
        const ended = this.core.renderBlock(out[0], out[1]);
        this.reportCount += out[0].length;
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

  const REVERB_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${DATTORRO_CORE_SRC}
    class Dattorro3DLoFiWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'mix', defaultValue: 0, minValue: 0, maxValue: 1, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.core = new Dattorro3DLoFiCore(sampleRate);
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
        this.core.processBlock(inL, inR, out[0], out[1], parameters.mix[0]);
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
    class LookaheadLimiterWorklet extends AudioWorkletProcessor {
      static get parameterDescriptors() {
        return [{ name: 'volume', defaultValue: 1.0, minValue: 0.0, maxValue: 2.5, automationRate: 'k-rate' }];
      }
      constructor() {
        super();
        this.core = new LookaheadLimiterCore(sampleRate);
        this.meterInterval = Math.max(256, Math.round(sampleRate / 24));
        this.meterCount = 0;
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
        this.core.processBlock(inL, inR, out[0], out[1], parameters.volume[0], 0.95);
        this.meterCount += out[0].length;
        if (this.meterCount >= this.meterInterval) {
          this.meterCount = 0;
          const grDb = this.core.minGain < 0.999 ? 20.0 * Math.log10(this.core.minGain) : 0.0;
          this.port.postMessage({ peakL: this.core.peakL, peakR: this.core.peakR, grDb });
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
  const state = {
    speed: 1.20,
    reverb: 0,
    pitchOn: false,
    pitchSemitones: 0.0,
    bass: 0,
    autoLoudness: false,
    beatIntensity: 100,
    vocalIntensity: 100,
    hfSmooth: 0,
    volume: 100,
    loop: true,
    hasTrack: false,
    isPlaying: false,
    trackName: '',
    durationSec: 0,
    currentSample: 0,
    sampleRate: 48000,
    useFallback: false,
  };

  const el = {
    toastContainer: document.getElementById('toast-container'),
    btnChangeHeader: document.getElementById('btn-change-header'),
    btnReset: document.getElementById('btn-reset'),
    btnExport: document.getElementById('btn-export'),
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

    meterDb: document.getElementById('meter-db'),
    meterGr: document.getElementById('meter-gr'),
    meterL: document.getElementById('meter-l'),
    meterR: document.getElementById('meter-r'),
    meterGrBar: document.getElementById('meter-gr-bar'),

    sliderSpeed: document.getElementById('slider-speed'),
    valSpeed: document.getElementById('val-speed'),
    sliderReverb: document.getElementById('slider-reverb'),
    valReverb: document.getElementById('val-reverb'),
    togglePitch: document.getElementById('toggle-pitch'),
    pitchWrap: document.getElementById('pitch-wrap'),
    sliderPitch: document.getElementById('slider-pitch'),
    valPitch: document.getElementById('val-pitch'),
    btnPitchZero: document.getElementById('btn-pitch-zero'),
    sliderBass: document.getElementById('slider-bass'),
    valBass: document.getElementById('val-bass'),
    toggleLoudness: document.getElementById('toggle-loudness'),
    valLoudness: document.getElementById('val-loudness'),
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
  let bassNode = null; // Preserved AiryBassAddonNode on Main Path
  let velvetSubNode = null;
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
    ready: false,
    beatL: null,
    beatR: null,
    vocalL: null,
    vocalR: null,
    beatBuffer: null,
    vocalBuffer: null,
    modelName: '',
    provider: '',
    baseMeta: ''
  };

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
  async function ensureAudioGraph() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC({ latencyHint: 'interactive' });
      state.sampleRate = audioCtx.sampleRate;
    }
    if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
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
        audioCtx.audioWorklet.addModule(STRETCH_WORKLET_URL),
        audioCtx.audioWorklet.addModule(BASS_WORKLET_URL),
        audioCtx.audioWorklet.addModule(VELVET_SUB_WORKLET_URL),
        audioCtx.audioWorklet.addModule(REVERB_WORKLET_URL),
        audioCtx.audioWorklet.addModule(HF_SMOOTH_WORKLET_URL),
        audioCtx.audioWorklet.addModule(LIMITER_WORKLET_URL),
      ]);

      // Stage 1: Phase-Locked Stretch & Pitch (with sample-locked dual-stem mixing)
      stretchNode = new AudioWorkletNode(audioCtx, 'phase-locked-stretch', {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });
      stretchNode.port.onmessage = (e) => {
        const d = e.data;
        if (d.type === 'pos' && !isScrubbing) {
          state.currentSample = d.pos;
        } else if (d.type === 'ended') {
          state.isPlaying = false;
          state.currentSample = 0;
          updatePlayUI();
        }
      };

      // Stage 3: Upgraded Parallel Velvet Sub-Bass System (Main Path + Sub-Processing Path)
      // 3A. Main Path: 24 Hz HPF (Q=0.707) -> 260 Hz Mud Removal (Q=1.4, up to -2.5 dB)
      //     -> Preserved AiryBassAddonNode -> 6ms phase-alignment delay matching native compressor lookahead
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

      // Web Audio DynamicsCompressorNode introduces a standard 6 ms internal lookahead delay
      mainAlignDelay = audioCtx.createDelay(0.05);
      mainAlignDelay.delayTime.value = 0.006;

      // 3B. Sub-Processing Path: Dual cascaded 95 Hz LPFs (Q=0.707 each) -> Velvet Sub-Octave Synth
      //     -> Dynamic Punch Compressor (-24 dB, knee 12 dB, 4:1, 15ms atk, 80ms rel) -> subWetGain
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

      // Stage 4: 3D Spatial + Lo-Fi Dattorro Reverb
      reverbNode = new AudioWorkletNode(audioCtx, 'dattorro-3d-lofi-reverb', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      // Stage 5: Adaptive High-Frequency Smoothness (post-reverb to tame bright tails & source harshness)
      hfSmoothNode = new AudioWorkletNode(audioCtx, 'hf-smoothness-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      // Stage 6: Master Output Protection
      // Track Volume -> Native Peak Compressor (-1.5 dB, knee 0, 20:1, 1ms atk, 50ms rel)
      // -> 5ms 4x True-Peak Brickwall Lookahead Limiter -> Final GainNode (0.95)
      masterVolGain = audioCtx.createGain();
      masterVolGain.gain.value = 1.0;

      masterCompNode = audioCtx.createDynamicsCompressor();
      masterCompNode.threshold.value = -1.5;
      masterCompNode.knee.value = 0.0;
      masterCompNode.ratio.value = 20.0;
      masterCompNode.attack.value = 0.001;
      masterCompNode.release.value = 0.05;

      limiterNode = new AudioWorkletNode(audioCtx, 'lookahead-limiter', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });
      limiterNode.port.onmessage = (e) => { liveMeter = e.data; };

      masterFinalGain = audioCtx.createGain();
      masterFinalGain.gain.value = 0.95;

      // Wire Full Parallel DSP Pipeline (sample-locked dual-stem stretch -> Velvet Sub-Bass -> Reverb -> HF Smooth -> Master)
      stretchNode.connect(mainHpf24);
      mainHpf24.connect(mainMudEq260);
      mainMudEq260.connect(bassNode);
      bassNode.connect(mainAlignDelay);
      mainAlignDelay.connect(bassSumBus);

      stretchNode.connect(subLpf1);
      subLpf1.connect(subLpf2);
      subLpf2.connect(velvetSubNode);
      velvetSubNode.connect(subPunchComp);
      subPunchComp.connect(subWetGain);
      subWetGain.connect(bassSumBus);

      // Summed Bus -> Reverb -> HF Smoothness -> Master Protection -> Analyser -> Output
      bassSumBus.connect(reverbNode);
      reverbNode.connect(hfSmoothNode);
      hfSmoothNode.connect(masterVolGain);
      masterVolGain.connect(masterCompNode);
      masterCompNode.connect(limiterNode);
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
  }

  // Smooth public API for Bass Boost (0 to 100) using setTargetAtTime(..., 0.03)
  function setBassBoost(amount) {
    const clamped = Math.max(0, Math.min(100, Number(amount) || 0));
    state.bass = Math.round(clamped);
    if (el.sliderBass) {
      el.sliderBass.value = state.bass;
      el.sliderBass.style.setProperty('--val-p', (state.bass / 100).toFixed(6));
    }
    if (el.valBass) {
      el.valBass.textContent = `+${state.bass}%`;
    }
    applyBassDSP(false);
  }

  function applyDSP(immediate = false) {
    if (!audioCtx || !analyserFFT) return;
    const now = audioCtx.currentTime;
    const tc = immediate ? 0.002 : 0.030;

    // 1. Speed, Pitch & Sample-Locked Beat/Vocal Stem Gains
    const beatGain = stemPctToGain(state.beatIntensity);
    const vocalGain = stemPctToGain(state.vocalIntensity);
    if (stretchNode) {
      stretchNode.port.postMessage({
        type: 'params',
        speed: state.speed,
        pitchOn: state.pitchOn,
        pitchSemitones: state.pitchSemitones,
        loop: state.loop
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

    // 3. Upgraded Velvet Sub-Bass + Main Path Mud Cut + Auto-Loudness
    applyBassDSP(immediate);

    // 4. 3D Lo-Fi Reverb
    const mix = state.reverb / 100.0;
    if (reverbNode) {
      reverbNode.parameters.get('mix').setTargetAtTime(mix, now, tc);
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

    // 6. Track Volume -> Master Compressor -> Lookahead True-Peak Limiter -> Final 0.95 Gain
    const volGain = volumeToGain(state.volume);
    if (masterVolGain && limiterNode) {
      masterVolGain.gain.setTargetAtTime(volGain, now, tc);
      limiterNode.parameters.get('volume').setTargetAtTime(1.0, now, tc);
    } else if (fbVolGain) {
      fbVolGain.gain.setTargetAtTime(volGain, now, tc);
    }
  }

  // Expose controlled DSP API for external integration / testing
  window.InfiniteAudioLabs = {
    setBassBoost,
    setAutoLoudness(enabled) {
      state.autoLoudness = Boolean(enabled);
      syncUI();
    },
    setBeatIntensity(pct) {
      state.beatIntensity = Math.max(0, Math.min(200, Math.round(Number(pct) || 0)));
      syncUI();
    },
    setVocalIntensity(pct) {
      state.vocalIntensity = Math.max(0, Math.min(200, Math.round(Number(pct) || 0)));
      syncUI();
    },
    setHighFreqSmoothness(pct) {
      state.hfSmooth = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
      syncUI();
    }
  };

  // =========================================================================
  // 7. TRANSPORT: PLAY / PAUSE / SEEK / SKIP
  // =========================================================================
  async function startPlayback(fromSample = state.currentSample) {
    if (!decodedBuffer) return;
    await ensureAudioGraph();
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
    updatePlayUI();
  }

  function seekToFraction(frac) {
    if (!decodedBuffer) return;
    const clamped = Math.max(0, Math.min(0.999, frac));
    const targetSample = Math.floor(clamped * decodedBuffer.length);
    state.currentSample = targetSample;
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
    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'seek', pos: nextSample });
    } else if (state.isPlaying) {
      startPlayback(nextSample);
    }
  }

  // =========================================================================
  // 8. LOAD AUDIO FILE & UPLOAD-TIME NEURAL STEM SEPARATION
  // =========================================================================
  function ensureStemWorker() {
    if (stemWorker) return stemWorker;
    stemWorker = new Worker(STEM_WORKER_URL, { type: 'module' });
    stemWorker.onerror = (err) => {
      console.error('[NeuralStemWorker] Worker error:', err);
      stemState.separating = false;
      stemState.ready = false;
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
      } else if (d.type === 'done') {
        if (!decodedBuffer) return;
        const origL = decodedBuffer.getChannelData(0);
        const origR = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : origL;
        const len = origL.length;
        const vocalL = d.vocalL;
        const vocalR = d.vocalR;

        // Exact phase-aligned residual derivation: Beat = Original - Vocal
        // Guarantees 1.0 * Beat + 1.0 * Vocal === Original (zero loss at 100% / 100%)
        const beatL = new Float32Array(len);
        const beatR = new Float32Array(len);
        for (let i = 0; i < len; i++) {
          beatL[i] = origL[i] - vocalL[i];
          beatR[i] = origR[i] - vocalR[i];
        }

        stemState.separating = false;
        stemState.ready = true;
        stemState.beatL = beatL;
        stemState.beatR = beatR;
        stemState.vocalL = vocalL;
        stemState.vocalR = vocalR;
        stemState.modelName = d.modelName;
        stemState.provider = d.provider;

        if (audioCtx && state.useFallback) {
          const sr = decodedBuffer.sampleRate;
          const bBuf = audioCtx.createBuffer(2, len, sr);
          bBuf.copyToChannel(beatL, 0);
          bBuf.copyToChannel(beatR, 1);
          const vBuf = audioCtx.createBuffer(2, len, sr);
          vBuf.copyToChannel(vocalL, 0);
          vBuf.copyToChannel(vocalR, 1);
          stemState.beatBuffer = bBuf;
          stemState.vocalBuffer = vBuf;
          if (state.isPlaying && fbSource) {
            const elapsed = (audioCtx.currentTime - fbStartCtxTime) * state.speed;
            const curSample = Math.floor(((fbStartOffset + elapsed) % decodedBuffer.duration) * sr);
            startPlayback(curSample);
          }
        }

        if (stretchNode) {
          const bLC = new Float32Array(beatL);
          const bRC = new Float32Array(beatR);
          const vLC = new Float32Array(vocalL);
          const vRC = new Float32Array(vocalR);
          stretchNode.port.postMessage(
            { type: 'loadStems', beatL: bLC, beatR: bRC, vocalL: vLC, vocalR: vRC, immediate: false },
            [bLC.buffer, bRC.buffer, vLC.buffer, vRC.buffer]
          );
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
        applyDSP(false);
        showToast(`Vocals & Beat separated (${d.provider})`);
      } else if (d.type === 'error') {
        stemState.separating = false;
        stemState.ready = false;
        el.trackMeta.textContent = `${stemState.baseMeta} · Neural Stems Unavailable`;
        if (!isExporting) el.exportProgress.classList.remove('visible');
        showToast(`Neural stem separation unavailable (${d.message}). Other studio controls remain active.`, true);
      }
    };
    return stemWorker;
  }

  function startNeuralStemSeparation(buffer, baseMeta) {
    stemState.jobId += 1;
    stemState.separating = true;
    stemState.ready = false;
    stemState.beatL = null;
    stemState.beatR = null;
    stemState.vocalL = null;
    stemState.vocalR = null;
    stemState.beatBuffer = null;
    stemState.vocalBuffer = null;
    stemState.baseMeta = baseMeta;

    if (window.location.protocol === 'file:') {
      stemState.separating = false;
      el.trackMeta.textContent = `${baseMeta} · Open via http:// or https:// for AI Stems`;
      showToast('Open via http://localhost or https:// to run Neural Vocal/Beat separation.', true);
      return;
    }

    try {
      const worker = ensureStemWorker();
      const left = new Float32Array(buffer.getChannelData(0));
      const right = new Float32Array(buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : buffer.getChannelData(0));
      el.trackMeta.textContent = `${baseMeta} · Starting Neural Separation...`;
      if (!isExporting) {
        el.exportProgress.classList.add('visible');
        el.exportStatus.textContent = 'Preparing Neural Vocal/Beat Engine...';
        el.exportPct.textContent = '0%';
        el.exportBar.style.width = '0%';
      }
      worker.postMessage(
        { type: 'separate', jobId: stemState.jobId, sampleRate: buffer.sampleRate, left, right },
        [left.buffer, right.buffer]
      );
    } catch (err) {
      stemState.separating = false;
      el.trackMeta.textContent = `${baseMeta} · Neural Stems Unavailable`;
      if (!isExporting) el.exportProgress.classList.remove('visible');
      showToast('Could not start neural separation worker. Other studio controls remain active.', true);
    }
  }

  async function loadBufferIntoStudio(buffer, name) {
    await ensureAudioGraph();
    pausePlayback();

    decodedBuffer = buffer;
    state.trackName = name;
    state.hasTrack = true;
    state.durationSec = buffer.duration;
    state.currentSample = 0;

    const left = buffer.getChannelData(0);
    const right = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : left;

    if (stretchNode) {
      const leftCopy = new Float32Array(left);
      const rightCopy = new Float32Array(right);
      stretchNode.port.postMessage(
        { type: 'load', left: leftCopy, right: rightCopy },
        [leftCopy.buffer, rightCopy.buffer]
      );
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

    const baseMeta = `${buffer.numberOfChannels === 2 ? 'Stereo' : 'Mono'} · ${formatTime(buffer.duration)}`;
    el.dropzone.classList.add('hidden');
    el.trackBar.classList.add('visible');
    el.btnChangeHeader.style.display = 'inline-flex';
    el.trackTitle.textContent = name;
    el.trackMeta.textContent = baseMeta;

    el.waveformEmpty.classList.add('hidden');
    el.waveformDecoding.classList.add('hidden');
    el.btnPlay.disabled = false;
    el.btnSkipBack.disabled = false;
    el.btnSkipFwd.disabled = false;
    el.btnExport.disabled = false;

    applyDSP(true);
    updatePlayUI();
    startNeuralStemSeparation(buffer, baseMeta);
  }

  async function handleFileUpload(file) {
    try {
      pausePlayback();
      el.waveformEmpty.classList.add('hidden');
      el.waveformDecoding.classList.remove('hidden');

      await ensureAudioGraph();
      const arrayBuf = await file.arrayBuffer();
      const decoded = await audioCtx.decodeAudioData(arrayBuf.slice(0));
      await loadBufferIntoStudio(decoded, file.name);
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

  function resizeCanvases() {
    const dpr = window.devicePixelRatio || 1;
    const sRect = el.specCanvas.parentElement.getBoundingClientRect();
    el.specCanvas.width = Math.max(1, Math.floor(sRect.width * dpr));
    el.specCanvas.height = Math.max(1, Math.floor(sRect.height * dpr));
    specCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const wRect = el.waveCanvas.parentElement.getBoundingClientRect();
    el.waveCanvas.width = Math.max(1, Math.floor(wRect.width * dpr));
    el.waveCanvas.height = Math.max(1, Math.floor(wRect.height * dpr));
    waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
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
    const t = (timestamp || 0) * 0.001;

    if (state.isPlaying && state.useFallback && fbSource && decodedBuffer) {
      const elapsed = (audioCtx.currentTime - fbStartCtxTime) * state.speed;
      const sec = (fbStartOffset + elapsed) % decodedBuffer.duration;
      state.currentSample = Math.floor(sec * decodedBuffer.sampleRate);
    }

    // --- A. 64-Bar Multi-Layered Liquid Spectrum Visualizer ---
    const sRect = el.specCanvas.parentElement.getBoundingClientRect();
    const sw = sRect.width;
    const sh = sRect.height;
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
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;
      specCtx.quadraticCurveTo(x1, y1, mx, my);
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

      if (liveBlend > 0.2 && val > 0.55) {
        specCtx.shadowColor = 'rgba(37, 99, 235, 0.30)';
        specCtx.shadowBlur = 8;
      } else {
        specCtx.shadowBlur = 0;
      }

      specCtx.fillStyle = barGrad;
      drawRoundedRect(specCtx, x, yBar, barW, hBar, barW * 0.5);
      specCtx.shadowBlur = 0;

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

    // --- B. Integrated Scrubbable Waveform Timeline ---
    const wRect = el.waveCanvas.parentElement.getBoundingClientRect();
    const ww = wRect.width;
    const wh = wRect.height;
    waveCtx.clearRect(0, 0, ww, wh);

    if (waveformPeaks && decodedBuffer) {
      const progress = Math.max(0, Math.min(1, state.currentSample / Math.max(1, decodedBuffer.length)));
      const playX = progress * ww;
      const n = waveformPeaks.length;
      const bw = ww / n;
      const midY = wh / 2;

      for (let i = 0; i < n; i++) {
        const x = i * bw;
        const amp = Math.max(0.06, waveformPeaks[i]) * (wh * 0.42);
        waveCtx.fillStyle = x <= playX ? '#2563EB' : '#CBD5E1';
        waveCtx.fillRect(x, midY - amp, Math.max(1, bw - 0.8), amp * 2);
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

    // --- D. Stereo Peak & Combined Master GR Meter ---
    if (state.isPlaying) {
      const pL = liveMeter.peakL || 0;
      const pR = liveMeter.peakR || 0;
      const compGr = masterCompNode ? Math.min(0, masterCompNode.reduction || 0) : 0;
      const limGr = liveMeter.grDb || 0;
      const totalGr = compGr + limGr;

      el.meterL.style.width = `${Math.min(100, pL * 100).toFixed(1)}%`;
      el.meterR.style.width = `${Math.min(100, pR * 100).toFixed(1)}%`;
      el.meterGrBar.style.width = `${Math.min(100, (Math.abs(totalGr) / 12) * 100).toFixed(1)}%`;

      const maxP = Math.max(pL, pR);
      const db = maxP > 0.00001 ? 20 * Math.log10(maxP) : -Infinity;
      el.meterDb.textContent = isFinite(db) ? `${db.toFixed(1)} dBFS` : '-∞ dBFS';
      el.meterGr.textContent = `GR ${totalGr.toFixed(1)} dB`;
    } else {
      el.meterL.style.width = '0%';
      el.meterR.style.width = '0%';
      el.meterGrBar.style.width = '0%';
      el.meterDb.textContent = '-∞ dBFS';
      el.meterGr.textContent = 'GR 0.0 dB';
    }
  }

  // =========================================================================
  // 10. PURE-JS CHUNKED OFFLINE STUDIO WAV EXPORTER (FULL 6-STAGE PARITY + TPDF)
  // =========================================================================
  function encodeWav16TPDF(left, right, sampleRate) {
    const n = left.length;
    const dataSize = n * 4;
    const buf = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };

    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 2, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 4, true);
    view.setUint16(32, 4, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, dataSize, true);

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

  async function exportStudioWav() {
    if (!decodedBuffer) return;
    isExporting = true;
    el.btnExport.disabled = true;
    el.exportBtnLabel.textContent = 'Rendering...';
    el.exportProgress.classList.add('visible');

    try {
      const sr = decodedBuffer.sampleRate;
      const rate = state.speed;
      const mix = state.reverb / 100.0;
      const effBass = computeEffectiveBassAmount(state.bass, state.volume, state.autoLoudness);
      const beatGain = stemPctToGain(state.beatIntensity);
      const vocalGain = stemPctToGain(state.vocalIntensity);
      const smoothAmt = state.hfSmooth / 100.0;
      const volGain = volumeToGain(state.volume);
      const subDriveGain = 1.25 * Math.pow(effBass, 0.88);
      const mudCutDb = -2.5 * effBass;

      const tailSec = mix > 0.001 ? 4.0 : 0.15;
      const totalFrames = Math.ceil(((decodedBuffer.duration / rate) + tailSec) * sr);

      // Instantiate identical DSP chain (sample-locked dual-stem stretch -> Velvet Sub-Bass -> Reverb -> HF Smooth -> Master)
      const stretch = new PhaseLockedStretchCore(sr);
      const srcL = decodedBuffer.getChannelData(0);
      const srcR = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : srcL;
      stretch.loadBuffers(srcL, srcR);
      if (stemState.ready && stemState.beatL && stemState.vocalL) {
        stretch.loadStems(stemState.beatL, stemState.beatR, stemState.vocalL, stemState.vocalR, true);
      }
      stretch.targetBeatGain = beatGain;
      stretch.beatGainSmooth = beatGain;
      stretch.targetVocalGain = vocalGain;
      stretch.vocalGainSmooth = vocalGain;
      stretch.speed = rate;
      stretch.pitchOn = state.pitchOn;
      stretch.pitchSemitones = state.pitchSemitones;
      stretch.loop = false;
      stretch.playing = true;
      stretch.fadeGain = 1.0;

      const mainHpf = new BiquadDF2T('highpass', 24.0, 0.707, 0.0, sr);
      const mainMud = new BiquadDF2T('peaking', 260.0, 1.4, mudCutDb, sr);
      const bassCore = new AiryBassAddonCore(sr);
      bassCore.amtSmooth = effBass;

      const subLp1 = new BiquadDF2T('lowpass', 95.0, 0.707, 0.0, sr);
      const subLp2 = new BiquadDF2T('lowpass', 95.0, 0.707, 0.0, sr);
      const subSynth = new VelvetSubSynthCore(sr);
      subSynth.amtSmooth = effBass;
      const subComp = new SoftKneeCompressorCore(sr, -24.0, 12.0, 4.0, 0.015, 0.08);

      const reverb = new Dattorro3DLoFiCore(sr);
      reverb.mixSmooth = mix;

      const hfSmooth = new HighFreqSmoothnessCore(sr);
      hfSmooth.amtSmooth = smoothAmt;
      hfSmooth.revSmooth = mix;

      const masterComp = new SoftKneeCompressorCore(sr, -1.5, 0.0, 20.0, 0.001, 0.05);
      const limiter = new LookaheadLimiterCore(sr);
      limiter.volSmooth = 1.0;

      // Account for deterministic 5ms lookahead limiter latency
      const latencyPad = limiter.lookahead;
      const renderTotal = totalFrames + latencyPad;
      const outL = new Float32Array(totalFrames);
      const outR = new Float32Array(totalFrames);

      const blockSize = 1024;
      const stL = new Float32Array(blockSize), stR = new Float32Array(blockSize);
      const mnL = new Float32Array(blockSize), mnR = new Float32Array(blockSize);
      const bsL = new Float32Array(blockSize), bsR = new Float32Array(blockSize);
      const sbL = new Float32Array(blockSize), sbR = new Float32Array(blockSize);
      const ssL = new Float32Array(blockSize), ssR = new Float32Array(blockSize);
      const scL = new Float32Array(blockSize), scR = new Float32Array(blockSize);
      const rvL = new Float32Array(blockSize), rvR = new Float32Array(blockSize);
      const hfL = new Float32Array(blockSize), hfR = new Float32Array(blockSize);
      const mcL = new Float32Array(blockSize), mcR = new Float32Array(blockSize);
      const lmL = new Float32Array(blockSize), lmR = new Float32Array(blockSize);

      let processed = 0;
      let chunkCounter = 0;

      while (processed < renderTotal) {
        const count = Math.min(blockSize, renderTotal - processed);
        const sL = count === blockSize ? stL : stL.subarray(0, count);
        const sR = count === blockSize ? stR : stR.subarray(0, count);
        const mL = count === blockSize ? mnL : mnL.subarray(0, count);
        const mR = count === blockSize ? mnR : mnR.subarray(0, count);
        const bL = count === blockSize ? bsL : bsL.subarray(0, count);
        const bR = count === blockSize ? bsR : bsR.subarray(0, count);
        const pL = count === blockSize ? sbL : sbL.subarray(0, count);
        const pR = count === blockSize ? sbR : sbR.subarray(0, count);
        const yL = count === blockSize ? ssL : ssL.subarray(0, count);
        const yR = count === blockSize ? ssR : ssR.subarray(0, count);
        const cL = count === blockSize ? scL : scL.subarray(0, count);
        const cR = count === blockSize ? scR : scR.subarray(0, count);
        const rL = count === blockSize ? rvL : rvL.subarray(0, count);
        const rR = count === blockSize ? rvR : rvR.subarray(0, count);
        const hL = count === blockSize ? hfL : hfL.subarray(0, count);
        const hR = count === blockSize ? hfR : hfR.subarray(0, count);
        const kL = count === blockSize ? mcL : mcL.subarray(0, count);
        const kR = count === blockSize ? mcR : mcR.subarray(0, count);
        const lL = count === blockSize ? lmL : lmL.subarray(0, count);
        const lR = count === blockSize ? lmR : lmR.subarray(0, count);

        // Stage 1: Sample-Locked Dual-Stem Stretch/Pitch
        stretch.renderBlock(sL, sR);

        // Stage 3A: Main Path (24 Hz HPF + 260 Hz Mud EQ + Airy Bass)
        for (let i = 0; i < count; i++) {
          mL[i] = mainMud.procL(mainHpf.procL(sL[i]));
          mR[i] = mainMud.procR(mainHpf.procR(sR[i]));
        }
        bassCore.processBlock(mL, mR, bL, bR, effBass);

        // Stage 3B: Parallel Velvet Sub-Processing Path
        if (effBass > 0.0005) {
          for (let i = 0; i < count; i++) {
            pL[i] = subLp2.procL(subLp1.procL(sL[i]));
            pR[i] = subLp2.procR(subLp1.procR(sR[i]));
          }
          subSynth.processBlock(pL, pR, yL, yR, effBass);
          subComp.processBlock(yL, yR, cL, cR);
          for (let i = 0; i < count; i++) {
            bL[i] += cL[i] * subDriveGain;
            bR[i] += cR[i] * subDriveGain;
          }
        }

        // Stage 4: 3D Dattorro Reverb
        reverb.processBlock(bL, bR, rL, rR, mix);

        // Stage 5: Adaptive HF Smoothness
        hfSmooth.processBlock(rL, rR, hL, hR, smoothAmt, mix);

        // Stage 6: Track Volume -> Master Compressor -> True-Peak Lookahead Limiter -> 0.95 Ceiling Gain
        for (let i = 0; i < count; i++) {
          hL[i] *= volGain;
          hR[i] *= volGain;
        }
        masterComp.processBlock(hL, hR, kL, kR);
        limiter.processBlock(kL, kR, lL, lR, 1.0, 0.95);

        // Write latency-compensated output with final 0.95 ceiling gain
        for (let i = 0; i < count; i++) {
          const outIdx = (processed + i) - latencyPad;
          if (outIdx >= 0 && outIdx < totalFrames) {
            outL[outIdx] = lL[i] * 0.95;
            outR[outIdx] = lR[i] * 0.95;
          }
        }

        processed += count;
        chunkCounter++;

        if (chunkCounter % 16 === 0) {
          const pct = Math.min(95, Math.round((processed / renderTotal) * 95));
          el.exportBar.style.width = `${pct}%`;
          el.exportPct.textContent = `${pct}%`;
          el.exportStatus.textContent = 'Rendering Infinite Audio Labs Master...';
          await new Promise(r => setTimeout(r, 0));
        }
      }

      el.exportBar.style.width = '98%';
      el.exportPct.textContent = '98%';
      el.exportStatus.textContent = 'Encoding 16-bit TPDF-Dithered Stereo WAV...';
      await new Promise(r => setTimeout(r, 0));

      const blob = encodeWav16TPDF(outL, outR, sr);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const base = (state.trackName || 'track').replace(/\.[^/.]+$/, '').replace(/[^\w\- ]+/g, '');
      a.href = url;
      a.download = `${base}_InfiniteAudioLabs.wav`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);

      el.exportBar.style.width = '100%';
      el.exportPct.textContent = '100%';
      el.exportStatus.textContent = 'Export Complete!';
      showToast('Studio WAV downloaded!');
      setTimeout(() => el.exportProgress.classList.remove('visible'), 2000);
    } catch (err) {
      console.error(err);
      showToast('Export failed. Please try again.', true);
    } finally {
      isExporting = false;
      el.btnExport.disabled = !decodedBuffer;
      el.exportBtnLabel.textContent = 'Export Studio WAV';
    }
  }

  // =========================================================================
  // 11. UI SYNC & EVENT LISTENERS
  // =========================================================================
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

    el.sliderReverb.value = state.reverb;
    el.sliderReverb.style.setProperty('--val-p', (state.reverb / 100).toFixed(6));
    el.valReverb.textContent = `${state.reverb}%`;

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

    applyDSP();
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

  // Studio Controls
  el.sliderSpeed.addEventListener('input', (e) => { state.speed = parseFloat(e.target.value); syncUI(); });
  el.sliderSpeed.addEventListener('dblclick', () => { state.speed = 1.20; syncUI(); });
  document.querySelectorAll('.speed-pill').forEach(btn => {
    btn.addEventListener('click', () => { state.speed = parseFloat(btn.dataset.speed); syncUI(); });
  });

  el.sliderReverb.addEventListener('input', (e) => { state.reverb = parseInt(e.target.value, 10); syncUI(); });
  el.sliderReverb.addEventListener('dblclick', () => { state.reverb = 0; syncUI(); });

  el.togglePitch.addEventListener('change', (e) => { state.pitchOn = e.target.checked; syncUI(); });
  el.sliderPitch.addEventListener('input', (e) => { state.pitchSemitones = parseFloat(e.target.value); syncUI(); });
  el.sliderPitch.addEventListener('dblclick', () => { state.pitchSemitones = 0.0; syncUI(); });
  el.btnPitchZero.addEventListener('click', () => { state.pitchSemitones = 0.0; syncUI(); });

  el.sliderBass.addEventListener('input', (e) => { setBassBoost(parseInt(e.target.value, 10)); });
  el.sliderBass.addEventListener('dblclick', () => { setBassBoost(0); });

  if (el.toggleLoudness) {
    el.toggleLoudness.addEventListener('change', (e) => {
      state.autoLoudness = e.target.checked;
      syncUI();
    });
  }

  if (el.sliderBeat) {
    el.sliderBeat.addEventListener('input', (e) => { state.beatIntensity = parseInt(e.target.value, 10); syncUI(); });
    el.sliderBeat.addEventListener('dblclick', () => { state.beatIntensity = 100; syncUI(); });
  }
  if (el.btnBeatReset) {
    el.btnBeatReset.addEventListener('click', () => { state.beatIntensity = 100; syncUI(); });
  }

  if (el.sliderVocal) {
    el.sliderVocal.addEventListener('input', (e) => { state.vocalIntensity = parseInt(e.target.value, 10); syncUI(); });
    el.sliderVocal.addEventListener('dblclick', () => { state.vocalIntensity = 100; syncUI(); });
  }
  if (el.btnVocalReset) {
    el.btnVocalReset.addEventListener('click', () => { state.vocalIntensity = 100; syncUI(); });
  }

  if (el.sliderSmooth) {
    el.sliderSmooth.addEventListener('input', (e) => { state.hfSmooth = parseInt(e.target.value, 10); syncUI(); });
    el.sliderSmooth.addEventListener('dblclick', () => { state.hfSmooth = 0; syncUI(); });
  }

  el.sliderVolume.addEventListener('input', (e) => { state.volume = parseInt(e.target.value, 10); syncUI(); });
  el.sliderVolume.addEventListener('dblclick', () => { state.volume = 100; syncUI(); });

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
      syncUI();
    });
  });

  el.btnReset.addEventListener('click', () => {
    state.speed = 1.20;
    state.reverb = 0;
    state.pitchOn = false;
    state.pitchSemitones = 0.0;
    state.bass = 0;
    state.autoLoudness = false;
    state.beatIntensity = 100;
    state.vocalIntensity = 100;
    state.hfSmooth = 0;
    state.volume = 100;
    syncUI();
    showToast('All controls reset.');
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !['INPUT', 'BUTTON'].includes(document.activeElement.tagName)) {
      e.preventDefault();
      if (state.hasTrack) el.btnPlay.click();
    }
  });

  window.addEventListener('resize', resizeCanvases);
  window.onload = () => {
    resizeCanvases();
    syncUI();
    requestAnimationFrame(renderLoop);
  };
})();