//! prints detection results for a PFM file in `-v3` style, for comparing with a
//! reference run: cargo run --release -p unsize --example cmp -- FILE [range threshold filter method]
use unsize::{Algorithm, Magnitude, Options, SignCounts, detect};

fn options<T: Algorithm + Copy>(method: T, args: &[String]) -> Options<T> {
    let mut opts = Options::for_method(method);
    if let Some(v) = args.get(1) {
        opts.range = v.parse().unwrap();
    }
    if let Some(v) = args.get(2) {
        opts.threshold = v.parse::<f32>().unwrap() / 100.0;
    }
    if let Some(v) = args.get(3) {
        opts.compression_filter = v.parse().unwrap();
    }
    opts
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(&args[0]).unwrap();
    let mut it = data.splitn(4, |&b| b == b'\n');
    it.next();
    let dims = String::from_utf8_lossy(it.next().unwrap()).to_string();
    it.next();
    let body = it.next().unwrap();
    let mut d = dims.split_whitespace().map(|v| v.parse::<usize>().unwrap());
    let (w, h) = (d.next().unwrap(), d.next().unwrap());
    // PFM stores rows bottom to top
    let mut px = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let o = ((h - 1 - y) * w + x) * 4;
            px[y * w + x] = f32::from_le_bytes(body[o..o + 4].try_into().unwrap());
        }
    }
    let det = match args.get(4).map(String::as_str).unwrap_or("sign") {
        "sign" => detect(&px, w, h, &options(SignCounts, &args)).unwrap(),
        "magnitude" => detect(&px, w, h, &options(Magnitude, &args)).unwrap(),
        other => panic!("unknown method {other:?}"),
    };
    for list in [&det.widths, &det.heights] {
        for r in list {
            print!("{}:{:.6} ", r.size, r.confidence);
        }
        println!();
    }
}
