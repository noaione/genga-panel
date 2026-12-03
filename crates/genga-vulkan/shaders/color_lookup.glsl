// Each (blue, green) pair indexes a dictionary of 256-bit rows.
uint color_hit(uint r, uint g, uint b) {
    uint pair = (b << 8u) | g;
    uint row_ids = lut.words[pair >> 1u];
    uint row = (row_ids >> (16u * (pair & 1u))) & 65535u;
    uint word = lut.words[32768u + row * 8u + (r >> 5u)];
    return (word >> (r & 31u)) & 1u;
}
