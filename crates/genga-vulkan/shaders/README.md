# Vulkan shaders

The GLSL kernels come from `vs-nimages/src/gpu` at
`bcb615987fed0dd48ad9b771fa097b4332d6af6d`. Histogram and deblur use the
binding's interleaved RGB layout. The checked-in SPIR-V lets Cargo build
without a shader compiler. Regenerate and validate it after editing GLSL.

```sh
for shader in *.comp; do
  glslangValidator -V --target-env vulkan1.1 -o "${shader%.comp}.spv" "$shader"
  spirv-val --target-env vulkan1.1 "${shader%.comp}.spv"
done
```
