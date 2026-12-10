//! writes the generated test images as PFM files so a reference tool can be run
//! on them: cargo run -p unsize --example dump -- OUT_DIR
#[path = "../tests/common/mod.rs"]
mod common;

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    for c in common::cases() {
        let mut out = format!("Pf\n{} {}\n-1.0\n", c.width, c.height).into_bytes();
        // PFM rows run bottom to top
        for row in c.pixels.chunks_exact(c.width).rev() {
            row.iter()
                .for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        }
        std::fs::write(dir.join(format!("{}.pfm", c.name)), out).unwrap();
    }
}
