/* RNN + LSTM forward passes in plain JavaScript.
   Identical maths to train.py (NumPy, from scratch):
   - RNN:  h_t = tanh(x_t @ Wxh^T + h_{t-1} @ Whh^T + bh);  y = h_T @ Why^T + by
   - LSTM: stacked gates [i, f, g, o] over z = [x_t, h_{t-1}], W shape (4H, in+H);
           c = f*c + i*g;  h = o * tanh(c);  y = h_T @ Wy^T + by
   Input window X is the NORMALISED 14x4 sequence; output is the normalised
   temp_max prediction (denormalise with sd[0], mu[0]). */
(function (global) {
  "use strict";

  function matVecT(M, v) {           // M (rows x cols) times v, i.e. v @ M^T
    var out = new Array(M.length);
    for (var i = 0; i < M.length; i++) {
      var s = 0, row = M[i];
      for (var j = 0; j < row.length; j++) s += row[j] * v[j];
      out[i] = s;
    }
    return out;
  }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  function predictRNN(p, X) {
    var H = p.bh.length, h = new Array(H).fill(0);
    for (var t = 0; t < X.length; t++) {
      var a = matVecT(p.Wxh, X[t]);
      var b = matVecT(p.Whh, h);
      for (var j = 0; j < H; j++) h[j] = Math.tanh(a[j] + b[j] + p.bh[j]);
    }
    var y = matVecT(p.Why, h);
    return y[0] + p.by[0];
  }

  function predictLSTM(p, X) {
    var H = p.Wy[0].length, h = new Array(H).fill(0), c = new Array(H).fill(0);
    for (var t = 0; t < X.length; t++) {
      var z = X[t].concat(h);                       // [x_t, h_{t-1}] like train.py
      var a = matVecT(p.W, z);
      for (var j = 0; j < 4 * H; j++) a[j] += p.b[j];
      var nh = new Array(H), nc = new Array(H);
      for (var k = 0; k < H; k++) {
        var gi = sigmoid(a[k]), gf = sigmoid(a[H + k]),
            gg = Math.tanh(a[2 * H + k]), go = sigmoid(a[3 * H + k]);
        nc[k] = gf * c[k] + gi * gg;
        nh[k] = go * Math.tanh(nc[k]);
      }
      h = nh; c = nc;
    }
    var y = matVecT(p.Wy, h);
    return y[0] + p.by[0];
  }

  function normaliseWindow(rawX, mu, sd) {
    return rawX.map(function (row) {
      return row.map(function (v, j) { return (v - mu[j]) / sd[j]; });
    });
  }
  function denormTempMax(z, mu, sd) { return z * sd[0] + mu[0]; }

  var api = { predictRNN: predictRNN, predictLSTM: predictLSTM,
              normaliseWindow: normaliseWindow, denormTempMax: denormTempMax };
  global.WeatherModels = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
