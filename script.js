(() => {
  'use strict';

  // =========================================================================
  // 1. SHARED PURE-JS DSP CORES (USED IN BOTH AUDIOWORKLETS & OFFLINE EXPORT)
  // =========================================================================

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
        this.seek(0);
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
            Lr[i] = (srcL[idx] + f * (srcL[idx + 1] - srcL[idx])) * w;
            Rr[i] = (srcR[idx] + f * (srcR[idx + 1] - srcR[idx])) * w;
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
              sL = srcL[idx];
              sR = srcR[idx];
              this.readPos += 1.0;
            } else if (this.loop) {
              this.readPos = 0;
              sL = srcL[0];
              sR = srcR[0];
            } else {
              ended = true;
              this.playing = false;
            }
          } else if (isPureResample) {
            if (this.readPos < srcLen - 1) {
              sL = this.catmullRom(srcL, this.readPos, srcLen);
              sR = this.catmullRom(srcR, this.readPos, srcLen);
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

  // --- Engine 2: Airy Parallel LR4 112 Hz Studio Bass Add-On ---
  const AIRY_BASS_CORE_SRC = `
    class BiquadDF2T {
      constructor(type, freq, Q, gainDb, sr) {
        this.b0 = 1; this.b1 = 0; this.b2 = 0; this.a1 = 0; this.a2 = 0;
        this.z1L = 0; this.z2L = 0;
        this.z1R = 0; this.z2R = 0;
        this.setCoeffs(type, freq, Q, gainDb, sr);
      }

      setCoeffs(type, freq, Q, gainDb, sr) {
        const w0 = (2.0 * Math.PI * freq) / sr;
        const cosW = Math.cos(w0);
        const sinW = Math.sin(w0);
        const alpha = sinW / (2.0 * Q);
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
        this.amtCoef = 1.0 - Math.exp(-1.0 / (0.012 * this.sr));
      }

      processBlock(inL, inR, outL, outR, targetAmt) {
        const len = outL.length;

        if (targetAmt <= 0.0005 && this.amtSmooth <= 0.0005) {
          for (let i = 0; i < len; i++) {
            outL[i] = inL[i];
            outR[i] = inR[i];
          }
          return;
        }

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

          const drive = 1.90 * Math.pow(amt, 0.85) * bloomFactor;
          const addL = (aL + warmL * (0.12 * amt)) * drive;
          const addR = (aR + warmR * (0.12 * amt)) * drive;

          const addPeak = Math.max(Math.abs(addL), Math.abs(addR));
          this.guardEnv += (addPeak > this.guardEnv ? gAtk : gRel) * (addPeak - this.guardEnv);
          let guardGain = 1.0;
          if (this.guardEnv > 0.58) {
            const over = this.guardEnv - 0.58;
            const targetPeak = 0.58 + (over / (1.0 + over * 2.2));
            guardGain = targetPeak / this.guardEnv;
          }

          outL[i] = highL + lowL + addL * guardGain;
          outR[i] = highR + lowR + addR * guardGain;
        }
      }
    }
  `;

  // --- Engine 3: Built-In 3D Spatial + Lo-Fi Dattorro Reverb ---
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

  // --- Engine 4: Track Volume + 5ms Lookahead Mastering Limiter ---
  const LIMITER_CORE_SRC = `
    class LookaheadLimiterCore {
      constructor(sampleRate) {
        this.sr = sampleRate || 48000;
        this.ceiling = 0.966; // -0.3 dBFS
        this.lookahead = Math.max(1, Math.round(0.005 * this.sr)); // 5ms
        let size = 64;
        while (size < this.lookahead + 32) size <<= 1;
        this.mask = size - 1;
        this.bufL = new Float32Array(size);
        this.bufR = new Float32Array(size);
        this.wp = 0;

        this.gain = 1.0;
        this.attackStep = 1.0 / this.lookahead;
        this.releaseCoef = Math.exp(-1.0 / (0.085 * this.sr)); // 85ms smooth release

        this.volSmooth = 1.0;
        this.volCoef = 1.0 - Math.exp(-1.0 / (0.010 * this.sr));

        this.peakL = 0;
        this.peakR = 0;
        this.minGain = 1.0;
      }

      softCeiling(x) {
        const ax = Math.abs(x);
        if (ax <= 0.985) return x;
        const over = (ax - 0.985) / 0.015;
        const shaped = 0.985 + 0.0149 * Math.tanh(over);
        return x < 0 ? -shaped : shaped;
      }

      processBlock(inL, inR, outL, outR, targetVolGain) {
        const len = outL.length;
        const mask = this.mask;
        const la = this.lookahead;
        const ceil = this.ceiling;
        const rel = this.releaseCoef;
        const vC = this.volCoef;

        for (let i = 0; i < len; i++) {
          this.volSmooth += vC * (targetVolGain - this.volSmooth);
          const sL = inL[i] * this.volSmooth;
          const sR = inR[i] * this.volSmooth;

          this.bufL[this.wp] = sL;
          this.bufR[this.wp] = sR;
          const rp = (this.wp - la) & mask;
          const dL = this.bufL[rp];
          const dR = this.bufR[rp];
          this.wp = (this.wp + 1) & mask;

          const inPeak = Math.max(Math.abs(sL), Math.abs(sR));
          const desiredGain = inPeak > ceil ? (ceil / inPeak) : 1.0;

          if (desiredGain < this.gain) {
            const step = Math.max((this.gain - desiredGain) * this.attackStep * 3.0, 0.0006);
            this.gain = Math.max(desiredGain, this.gain - step);
          } else {
            this.gain = 1.0 - rel * (1.0 - this.gain);
            if (this.gain > 0.99999) this.gain = 1.0;
          }

          const dPeak = Math.max(Math.abs(dL), Math.abs(dR));
          const appliedGain = (dPeak * this.gain > ceil) ? (ceil / dPeak) : this.gain;

          const oL = this.softCeiling(dL * appliedGain);
          const oR = this.softCeiling(dR * appliedGain);
          outL[i] = oL;
          outR[i] = oR;

          const aL = Math.abs(oL);
          const aR = Math.abs(oR);
          if (aL > this.peakL) this.peakL = aL;
          if (aR > this.peakR) this.peakR = aR;
          if (appliedGain < this.minGain) this.minGain = appliedGain;
        }
      }
    }
  `;

  // Instantiate the exact same DSP cores in main thread for Offline WAV Export
  const PhaseLockedStretchCore = new Function(`${PHASE_LOCKED_CORE_SRC}; return PhaseLockedStretchCore;`)();
  const AiryBassAddonCore = new Function(`${AIRY_BASS_CORE_SRC}; return AiryBassAddonCore;`)();
  const Dattorro3DLoFiCore = new Function(`${DATTORRO_CORE_SRC}; return Dattorro3DLoFiCore;`)();
  const LookaheadLimiterCore = new Function(`${LIMITER_CORE_SRC}; return LookaheadLimiterCore;`)();

  // =========================================================================
  // 2. INLINE AUDIOWORKLET BLOB URLS
  // =========================================================================
  const STRETCH_WORKLET_URL = URL.createObjectURL(new Blob([`
    ${PHASE_LOCKED_CORE_SRC}
    class PhaseLockedStretchWorklet extends AudioWorkletProcessor {
      constructor() {
        super();
        this.core = new PhaseLockedStretchCore(sampleRate);
        this.reportInterval = Math.max(256, Math.round(sampleRate / 30));
        this.reportCount = 0;

        this.port.onmessage = (e) => {
          const d = e.data;
          if (d.type === 'load') {
            this.core.loadBuffers(d.left, d.right);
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

      process(inputs, outputs) {
        const out = outputs[0];
        if (!out || out.length < 2) return true;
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
        this.core.processBlock(inL, inR, out[0], out[1], parameters.volume[0]);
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
    sliderVolume: document.getElementById('slider-volume'),
    valVolume: document.getElementById('val-volume'),
  };

  // Audio Graph Nodes
  let audioCtx = null;
  let decodedBuffer = null;
  let stretchNode = null;
  let bassNode = null;
  let reverbNode = null;
  let limiterNode = null;
  let analyserFFT = null;

  // Fallback Nodes (if AudioWorklet is restricted)
  let fbSource = null;
  let fbStartCtxTime = 0;
  let fbStartOffset = 0;
  let fbBassGain = null;
  let fbConvolver = null;
  let fbWetGain = null;
  let fbDryGain = null;
  let fbVolGain = null;
  let fbCompressor = null;
  let fbSourceBus = null;

  // Visual State
  let waveformPeaks = null;
  let liveMeter = { peakL: 0, peakR: 0, grDb: 0 };
  let isScrubbing = false;

  // =========================================================================
  // 4. UTILITIES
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
  // 5. INITIALIZE AUDIO GRAPH (AUDIOWORKLET STUDIO ENGINE + FALLBACK)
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
        audioCtx.audioWorklet.addModule(REVERB_WORKLET_URL),
        audioCtx.audioWorklet.addModule(LIMITER_WORKLET_URL),
      ]);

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

      bassNode = new AudioWorkletNode(audioCtx, 'airy-bass-addon', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      reverbNode = new AudioWorkletNode(audioCtx, 'dattorro-3d-lofi-reverb', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });

      limiterNode = new AudioWorkletNode(audioCtx, 'lookahead-limiter', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });
      limiterNode.port.onmessage = (e) => { liveMeter = e.data; };

      // Full Studio Chain -> Analyser tapped AFTER full DSP chain
      stretchNode.connect(bassNode);
      bassNode.connect(reverbNode);
      reverbNode.connect(limiterNode);
      limiterNode.connect(analyserFFT);
      analyserFFT.connect(audioCtx.destination);

      state.useFallback = false;
    } catch (err) {
      console.warn('AudioWorklet unavailable, using compatibility Web Audio graph:', err);
      state.useFallback = true;
      const Q_BUTT = Math.SQRT1_2;

      fbSourceBus = audioCtx.createGain();
      const fbSumBus = audioCtx.createGain();

      const hp1 = audioCtx.createBiquadFilter(); hp1.type = 'highpass'; hp1.frequency.value = 112; hp1.Q.value = Q_BUTT;
      const hp2 = audioCtx.createBiquadFilter(); hp2.type = 'highpass'; hp2.frequency.value = 112; hp2.Q.value = Q_BUTT;
      const lp1 = audioCtx.createBiquadFilter(); lp1.type = 'lowpass'; lp1.frequency.value = 112; lp1.Q.value = Q_BUTT;
      const lp2 = audioCtx.createBiquadFilter(); lp2.type = 'lowpass'; lp2.frequency.value = 112; lp2.Q.value = Q_BUTT;
      const subHp = audioCtx.createBiquadFilter(); subHp.type = 'highpass'; subHp.frequency.value = 26; subHp.Q.value = Q_BUTT;
      const subBell = audioCtx.createBiquadFilter(); subBell.type = 'peaking'; subBell.frequency.value = 48; subBell.Q.value = 0.75; subBell.gain.value = 4.5;
      fbBassGain = audioCtx.createGain(); fbBassGain.gain.value = 0;

      fbSourceBus.connect(hp1); hp1.connect(hp2); hp2.connect(fbSumBus);
      fbSourceBus.connect(lp1); lp1.connect(lp2); lp2.connect(fbSumBus);
      lp2.connect(subHp); subHp.connect(subBell); subBell.connect(fbBassGain); fbBassGain.connect(fbSumBus);

      fbDryGain = audioCtx.createGain();
      fbWetGain = audioCtx.createGain();
      fbConvolver = audioCtx.createConvolver();
      fbConvolver.buffer = createFallbackLoFiIR(audioCtx);
      fbVolGain = audioCtx.createGain();
      fbCompressor = audioCtx.createDynamicsCompressor();
      fbCompressor.threshold.value = -1.2;
      fbCompressor.knee.value = 3;
      fbCompressor.ratio.value = 12;
      fbCompressor.attack.value = 0.003;
      fbCompressor.release.value = 0.085;

      fbSumBus.connect(fbDryGain);
      fbSumBus.connect(fbConvolver);
      fbConvolver.connect(fbWetGain);
      fbDryGain.connect(fbVolGain);
      fbWetGain.connect(fbVolGain);
      fbVolGain.connect(fbCompressor);
      fbCompressor.connect(analyserFFT);
      analyserFFT.connect(audioCtx.destination);
    }

    applyDSP(true);
  }

  // =========================================================================
  // 6. REAL-TIME DSP UPDATES
  // =========================================================================
  function applyDSP(immediate = false) {
    if (!audioCtx || !analyserFFT) return;
    const now = audioCtx.currentTime;
    const tc = immediate ? 0.002 : 0.025;

    // 1. Speed & Pitch
    if (stretchNode) {
      stretchNode.port.postMessage({
        type: 'params',
        speed: state.speed,
        pitchOn: state.pitchOn,
        pitchSemitones: state.pitchSemitones,
        loop: state.loop
      });
    } else if (fbSource) {
      fbSource.playbackRate.setTargetAtTime(state.speed, now, tc);
    }

    // 2. Airy Parallel LR4 Bass Add-On
    const bAmt = state.bass / 100;
    if (bassNode) {
      bassNode.parameters.get('amount').setTargetAtTime(bAmt, now, tc);
    } else if (fbBassGain) {
      fbBassGain.gain.setTargetAtTime(1.85 * Math.pow(bAmt, 0.85), now, tc);
    }

    // 3. 3D Lo-Fi Reverb
    const mix = state.reverb / 100;
    if (reverbNode) {
      reverbNode.parameters.get('mix').setTargetAtTime(mix, now, tc);
    } else if (fbWetGain && fbDryGain) {
      fbWetGain.gain.setTargetAtTime(Math.pow(mix, 0.82) * 1.1, now, tc);
      fbDryGain.gain.setTargetAtTime(1.0 - 0.35 * mix * mix, now, tc);
    }

    // 4. Track Volume & Limiter
    const volGain = volumeToGain(state.volume);
    if (limiterNode) {
      limiterNode.parameters.get('volume').setTargetAtTime(volGain, now, tc);
    } else if (fbVolGain) {
      fbVolGain.gain.setTargetAtTime(volGain, now, tc);
    }
  }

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
      fbSource = audioCtx.createBufferSource();
      fbSource.buffer = decodedBuffer;
      fbSource.loop = state.loop;
      fbSource.playbackRate.value = state.speed;
      fbSource.connect(fbSourceBus);
      fbStartCtxTime = audioCtx.currentTime;
      fbStartOffset = pos / decodedBuffer.sampleRate;
      fbSource.start(0, fbStartOffset);
      fbSource.onended = () => {
        if (state.isPlaying && !state.loop) {
          state.isPlaying = false;
          state.currentSample = 0;
          updatePlayUI();
        }
      };
    }
    updatePlayUI();
  }

  function stopFallback() {
    if (fbSource) {
      try { fbSource.onended = null; fbSource.stop(); fbSource.disconnect(); } catch (_) {}
      fbSource = null;
    }
  }

  function pausePlayback() {
    if (!state.isPlaying) return;
    if (stretchNode) {
      stretchNode.port.postMessage({ type: 'pause' });
    } else if (fbSource && decodedBuffer) {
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
  // 8. LOAD AUDIO FILE
  // =========================================================================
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

    el.dropzone.classList.add('hidden');
    el.trackBar.classList.add('visible');
    el.btnChangeHeader.style.display = 'inline-flex';
    el.trackTitle.textContent = name;
    el.trackMeta.textContent = `${buffer.numberOfChannels === 2 ? 'Stereo' : 'Mono'} · ${formatTime(buffer.duration)}`;

    el.waveformEmpty.classList.add('hidden');
    el.waveformDecoding.classList.add('hidden');
    el.btnPlay.disabled = false;
    el.btnSkipBack.disabled = false;
    el.btnSkipFwd.disabled = false;
    el.btnExport.disabled = false;

    applyDSP(true);
    updatePlayUI();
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
  let liveBlend = 0.0; // Smooth crossfade between idle breathing (0) and live audio (1)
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

    // Compute raw targets & sub/kick energy (24-110 Hz)
    let subSum = 0;
    let subCount = 0;
    for (let i = 0; i < NUM_BARS; i++) {
      // Idle multi-harmonic traveling sine wave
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

    // Smooth bass-reactive aura energy
    const targetBassGlow = subCount > 0 ? (subSum / subCount) * liveBlend : 0.0;
    bassGlowEnergy += (targetBassGlow - bassGlowEnergy) * 0.16;

    // Subtle neighbor-blending + spring-damped liquid physics (attack 0.38, decay 0.14)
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

      // Floating peak-hold cap with brief hold + gentle gravity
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

    // Layer 1: Bass-Reactive Ambient Aura (24–110 Hz glow on left lower-frequency zone)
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

    // Layer 2: Silk Ambient Wave Ribbon (smooth quadratic curve behind bars)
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

    // Crisp 1.5px ribbon top stroke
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

    // Delicate horizontal center-axis hairline
    specCtx.fillStyle = '#E2E8F0';
    specCtx.fillRect(padX, baselineY, usableW, 1);

    // Bar Gradients (smoothly crossfade from calm translucent idle blue to vibrant Royal Cobalt)
    const activeAlpha = 0.22 + 0.78 * liveBlend;
    const barGrad = specCtx.createLinearGradient(0, baselineY - maxBarH, 0, baselineY);
    barGrad.addColorStop(0.0, `rgba(96, 165, 250, ${activeAlpha.toFixed(3)})`);
    barGrad.addColorStop(0.45, `rgba(37, 99, 235, ${activeAlpha.toFixed(3)})`);
    barGrad.addColorStop(1.0, `rgba(29, 78, 216, ${activeAlpha.toFixed(3)})`);

    const reflGrad = specCtx.createLinearGradient(0, baselineY, 0, sh);
    reflGrad.addColorStop(0.0, `rgba(37, 99, 235, ${(0.14 * (0.4 + 0.6 * liveBlend)).toFixed(3)})`);
    reflGrad.addColorStop(1.0, 'rgba(37, 99, 235, 0.0)');

    // Layer 3, 4 & 5: Rounded Pill Bars + Glassy Mirror Reflection + Floating Peak-Hold Caps
    for (let i = 0; i < NUM_BARS; i++) {
      const x = padX + i * slotW + barOffset;
      const val = barHeights[i];
      const hBar = Math.max(3, val * maxBarH);
      const yBar = baselineY - hBar;

      // Subtle soft shadow bloom on lively peaks
      if (liveBlend > 0.2 && val > 0.55) {
        specCtx.shadowColor = 'rgba(37, 99, 235, 0.30)';
        specCtx.shadowBlur = 8;
      } else {
        specCtx.shadowBlur = 0;
      }

      specCtx.fillStyle = barGrad;
      drawRoundedRect(specCtx, x, yBar, barW, hBar, barW * 0.5);
      specCtx.shadowBlur = 0;

      // Glassy mirror reflection beneath hairline
      const hRefl = Math.min(reflMaxH, hBar * 0.30);
      if (hRefl > 1) {
        specCtx.fillStyle = reflGrad;
        drawRoundedRect(specCtx, x, baselineY + 2, barW, hRefl, barW * 0.5);
      }

      // Floating peak-hold micro-pill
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

    // --- D. Stereo Peak & Limiter GR Meter ---
    if (state.isPlaying) {
      const pL = liveMeter.peakL || 0;
      const pR = liveMeter.peakR || 0;
      const gr = liveMeter.grDb || 0;
      el.meterL.style.width = `${Math.min(100, pL * 100).toFixed(1)}%`;
      el.meterR.style.width = `${Math.min(100, pR * 100).toFixed(1)}%`;
      el.meterGrBar.style.width = `${Math.min(100, (Math.abs(gr) / 12) * 100).toFixed(1)}%`;

      const maxP = Math.max(pL, pR);
      const db = maxP > 0.00001 ? 20 * Math.log10(maxP) : -Infinity;
      el.meterDb.textContent = isFinite(db) ? `${db.toFixed(1)} dBFS` : '-∞ dBFS';
      el.meterGr.textContent = `GR ${gr.toFixed(1)} dB`;
    } else {
      el.meterL.style.width = '0%';
      el.meterR.style.width = '0%';
      el.meterGrBar.style.width = '0%';
      el.meterDb.textContent = '-∞ dBFS';
      el.meterGr.textContent = 'GR 0.0 dB';
    }
  }

  // =========================================================================
  // 10. PURE-JS CHUNKED OFFLINE STUDIO WAV EXPORTER (TPDF DITHERED 16-BIT)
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
    el.btnExport.disabled = true;
    el.exportBtnLabel.textContent = 'Rendering...';
    el.exportProgress.classList.add('visible');

    try {
      const sr = decodedBuffer.sampleRate;
      const rate = state.speed;
      const mix = state.reverb / 100;
      const bassAmt = state.bass / 100;
      const volGain = volumeToGain(state.volume);

      const tailSec = mix > 0.001 ? 4.0 : 0.1;
      const totalFrames = Math.ceil(((decodedBuffer.duration / rate) + tailSec) * sr);
      const outL = new Float32Array(totalFrames);
      const outR = new Float32Array(totalFrames);

      const stretch = new PhaseLockedStretchCore(sr);
      const srcL = decodedBuffer.getChannelData(0);
      const srcR = decodedBuffer.numberOfChannels > 1 ? decodedBuffer.getChannelData(1) : srcL;
      stretch.loadBuffers(srcL, srcR);
      stretch.speed = rate;
      stretch.pitchOn = state.pitchOn;
      stretch.pitchSemitones = state.pitchSemitones;
      stretch.loop = false;
      stretch.playing = true;
      stretch.fadeGain = 1.0;

      const bassCore = new AiryBassAddonCore(sr);
      bassCore.amtSmooth = bassAmt;

      const reverb = new Dattorro3DLoFiCore(sr);
      reverb.mixSmooth = mix;

      const limiter = new LookaheadLimiterCore(sr);
      limiter.volSmooth = volGain;

      const blockSize = 1024;
      const stL = new Float32Array(blockSize);
      const stR = new Float32Array(blockSize);
      const bsL = new Float32Array(blockSize);
      const bsR = new Float32Array(blockSize);
      const rvL = new Float32Array(blockSize);
      const rvR = new Float32Array(blockSize);
      const lmL = new Float32Array(blockSize);
      const lmR = new Float32Array(blockSize);

      let offset = 0;
      let chunkCounter = 0;

      while (offset < totalFrames) {
        const count = Math.min(blockSize, totalFrames - offset);
        const sL = count === blockSize ? stL : stL.subarray(0, count);
        const sR = count === blockSize ? stR : stR.subarray(0, count);
        const bL = count === blockSize ? bsL : bsL.subarray(0, count);
        const bR = count === blockSize ? bsR : bsR.subarray(0, count);
        const rL = count === blockSize ? rvL : rvL.subarray(0, count);
        const rR = count === blockSize ? rvR : rvR.subarray(0, count);
        const lL = count === blockSize ? lmL : lmL.subarray(0, count);
        const lR = count === blockSize ? lmR : lmR.subarray(0, count);

        stretch.renderBlock(sL, sR);
        bassCore.processBlock(sL, sR, bL, bR, bassAmt);
        reverb.processBlock(bL, bR, rL, rR, mix);
        limiter.processBlock(rL, rR, lL, lR, volGain);

        outL.set(lL, offset);
        outR.set(lR, offset);
        offset += count;
        chunkCounter++;

        if (chunkCounter % 16 === 0) {
          const pct = Math.min(95, Math.round((offset / totalFrames) * 95));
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

  // 5 Controls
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

  el.sliderBass.addEventListener('input', (e) => { state.bass = parseInt(e.target.value, 10); syncUI(); });
  el.sliderBass.addEventListener('dblclick', () => { state.bass = 0; syncUI(); });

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
      else if (target === 'bass') state.bass = val;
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
