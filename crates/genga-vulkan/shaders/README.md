# Lookup shader

`map.comp` comes from the GLSL lookup kernel in
`vs-nimages/src/gpu/map.rs` at `bcb615987fed0dd48ad9b771fa097b4332d6af6d`.
The checked-in SPIR-V lets Cargo builds use the shader without a shader
compiler installed. Regenerate and validate it after editing the source.

```sh
glslangValidator -V --target-env vulkan1.1 -o map.spv map.comp
spirv-val --target-env vulkan1.1 map.spv
```
