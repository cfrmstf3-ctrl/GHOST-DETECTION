/* Self-contained offline QR Code SVG encoder (ISO/IEC 18004 Byte Mode, EC Level M, Versions 1..6)
   Zero external CDN or internet required. */
(function (root) {
  const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
  for (let i = 0, x = 1; i < 255; i++) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 256) x ^= 285; }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
  const gfMul = (a, b) => (a === 0 || b === 0) ? 0 : EXP[LOG[a] + LOG[b]];

  function rsGenPoly(deg) {
    let p = [1];
    for (let i = 0; i < deg; i++) {
      const next = new Array(p.length + 1).fill(0);
      for (let j = 0; j < p.length; j++) {
        next[j] ^= p[j];
        next[j + 1] ^= gfMul(p[j], EXP[i]);
      }
      p = next;
    }
    return p;
  }

  function rsRemainder(data, ecLen) {
    const gen = rsGenPoly(ecLen);
    const res = new Uint8Array(ecLen);
    for (let i = 0; i < data.length; i++) {
      const factor = data[i] ^ res[0];
      res.copyWithin(0, 1);
      res[ecLen - 1] = 0;
      for (let j = 0; j < ecLen; j++) res[j] ^= gfMul(gen[j + 1], factor);
    }
    return res;
  }

  // Version tables (EC Level M): [dataBytes, ecPerBlock, blocks, alignPositions]
  const VERSIONS = [
    null,
    { cap: 16, ec: 10, blocks: 1, align: [] },
    { cap: 28, ec: 16, blocks: 1, align: [6, 18] },
    { cap: 44, ec: 26, blocks: 1, align: [6, 22] },
    { cap: 64, ec: 18, blocks: 2, align: [6, 26] },
    { cap: 86, ec: 24, blocks: 2, align: [6, 30] },
    { cap: 108, ec: 16, blocks: 4, align: [6, 34] },
  ];

  function encodeQR(text) {
    const bytes = new TextEncoder().encode(text);
    let ver = 1;
    while (ver < VERSIONS.length && bytes.length + 2 > VERSIONS[ver].cap) ver++;
    if (ver >= VERSIONS.length) ver = VERSIONS.length - 1;
    const info = VERSIONS[ver];
    const size = ver * 4 + 17;

    // Bit buffer: Mode 0100 (Byte), 8-bit length, payload, terminator, pad bytes
    const bits = [];
    const pushBits = (val, len) => { for (let i = len - 1; i >= 0; i--) bits.push((val >> i) & 1); };
    pushBits(0b0100, 4);
    const take = Math.min(bytes.length, info.cap - 2);
    pushBits(take, 8);
    for (let i = 0; i < take; i++) pushBits(bytes[i], 8);
    const maxBits = info.cap * 8;
    for (let i = 0; i < 4 && bits.length < maxBits; i++) bits.push(0);
    while (bits.length % 8 !== 0) bits.push(0);
    const padBytes = [0xec, 0x11];
    for (let p = 0; bits.length < maxBits; p++) pushBits(padBytes[p & 1], 8);

    const data = new Uint8Array(info.cap);
    for (let i = 0; i < info.cap; i++) {
      let b = 0;
      for (let j = 0; j < 8; j++) b = (b << 1) | bits[i * 8 + j];
      data[i] = b;
    }

    // Split into blocks + RS error correction + interleave
    const blkSize = Math.floor(info.cap / info.blocks);
    const dataBlocks = [], ecBlocks = [];
    for (let b = 0; b < info.blocks; b++) {
      const slice = data.slice(b * blkSize, (b + 1) * blkSize);
      dataBlocks.push(slice);
      ecBlocks.push(rsRemainder(slice, info.ec));
    }
    const codewords = [];
    for (let i = 0; i < blkSize; i++) for (let b = 0; b < info.blocks; b++) codewords.push(dataBlocks[b][i]);
    for (let i = 0; i < info.ec; i++) for (let b = 0; b < info.blocks; b++) codewords.push(ecBlocks[b][i]);

    const mat = Array.from({ length: size }, () => new Int8Array(size)); // 0 empty, 1 dark, -1 light
    const isFunc = Array.from({ length: size }, () => new Uint8Array(size));
    const setF = (r, c, dark) => {
      if (r < 0 || c < 0 || r >= size || c >= size) return;
      mat[r][c] = dark ? 1 : -1;
      isFunc[r][c] = 1;
    };

    const drawFinder = (tr, tc) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const r = tr + dr, c = tc + dc;
          if (r < 0 || c < 0 || r >= size || c >= size) continue;
          const dark = (dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6) &&
            (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
          setF(r, c, dark);
        }
      }
    };
    drawFinder(0, 0);
    drawFinder(0, size - 7);
    drawFinder(size - 7, 0);

    // Timing patterns
    for (let i = 8; i < size - 8; i++) { setF(6, i, (i & 1) === 0); setF(i, 6, (i & 1) === 0); }
    // Alignment patterns
    for (const ar of info.align) {
      for (const ac of info.align) {
        if (isFunc[ar][ac]) continue;
        for (let dr = -2; dr <= 2; dr++) {
          for (let dc = -2; dc <= 2; dc++) {
            setF(ar + dr, ac + dc, Math.max(Math.abs(dr), Math.abs(dc)) !== 1);
          }
        }
      }
    }
    // Dark module + reserve format info
    setF(size - 8, 8, true);
    for (let i = 0; i < 9; i++) {
      if (!isFunc[8][i]) setF(8, i, false);
      if (!isFunc[i][8]) setF(i, 8, false);
    }
    for (let i = 0; i < 8; i++) {
      setF(8, size - 1 - i, false);
      setF(size - 1 - i, 8, false);
    }

    // Place data bits in zig-zag columns, apply mask 0: (r + c) % 2 === 0
    let bitIdx = 0;
    const totalBits = codewords.length * 8;
    for (let right = size - 1; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let v = 0; v < size; v++) {
        const r = (((right + 1) & 2) === 0) ? (size - 1 - v) : v;
        for (let dx = 0; dx < 2; dx++) {
          const c = right - dx;
          if (isFunc[r][c]) continue;
          let bit = 0;
          if (bitIdx < totalBits) bit = (codewords[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1;
          bitIdx++;
          if (((r + c) & 1) === 0) bit ^= 1; // Mask pattern 0
          mat[r][c] = bit ? 1 : -1;
        }
      }
    }

    // Format info for EC Level M (00) + Mask 0 (000) -> 5-bit data = 00000 -> BCH + mask 0x5412 = 0x5412
    const fmt = 0x5412;
    for (let i = 0; i <= 5; i++) setF(8, i, ((fmt >> (14 - i)) & 1) === 1);
    setF(8, 7, ((fmt >> 8) & 1) === 1);
    setF(8, 8, ((fmt >> 7) & 1) === 1);
    setF(7, 8, ((fmt >> 6) & 1) === 1);
    for (let i = 0; i < 6; i++) setF(5 - i, 8, ((fmt >> (5 - i)) & 1) === 1);
    for (let i = 0; i < 8; i++) setF(8, size - 8 + i, ((fmt >> (7 - i)) & 1) === 1);
    for (let i = 0; i < 7; i++) setF(size - 1 - i, 8, ((fmt >> (14 - i)) & 1) === 1);

    return { size, mat };
  }

  root.renderGhostQR = function (container, text, pxSize) {
    const { size, mat } = encodeQR(text);
    const pad = 4, total = size + pad * 2;
    let d = "";
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        if (mat[r][c] === 1) d += `M${c + pad},${r + pad}h1v1h-1z`;
      }
    }
    const sz = pxSize || 220;
    container.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="${sz}" height="${sz}" viewBox="0 0 ${total} ${total}" shape-rendering="crispEdges" style="border-radius:12px;background:#ffffff;display:block"><rect width="${total}" height="${total}" fill="#ffffff"/><path d="${d}" fill="#090d16"/></svg>`;
  };
})(window);
