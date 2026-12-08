// E-nose pipeline: 1) pembersihan  2) olah dataset  3) olah sinyal  -> dashboard.html
use calamine::{open_workbook_auto, Data, Reader};
use std::collections::BTreeMap;
use std::{env, fs, path::{Path, PathBuf}};

struct Sample { label: String, ch: Vec<Vec<f64>> } // ch[channel][t]
struct Ds { name: &'static str, src: &'static str, chn: Vec<String>, s: Vec<Sample>, by_pts: bool }
#[derive(Default)]
struct Rep { samples: usize, ch_in: usize, ch_out: usize, pts_in: usize, nan: usize, outl: usize, dup: usize, dropped: Vec<String> }
#[derive(Default)]
struct Sig { ch: String, raw: Vec<f64>, sm: Vec<f64>, resp: Vec<f64>, spec: Vec<f64>, peak: f64, vmax: f64, tpk: f64, area: f64, snr: f64 }

fn num(d: &Data) -> f64 { match d { Data::Float(f) => *f, Data::Int(i) => *i as f64, Data::String(s) => s.trim().parse().unwrap_or(f64::NAN), _ => f64::NAN } }
fn pf(s: &str) -> f64 { s.trim().parse().unwrap_or(f64::NAN) }
fn find(root: &Path, pre: &str) -> PathBuf {
    fs::read_dir(root).unwrap().flatten().map(|e| e.path()).find(|p| p.file_name().unwrap().to_string_lossy().starts_with(pre)).expect("folder dataset tidak ketemu")
}
fn med(v: &mut [f64]) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }
fn transpose(rows: &[Vec<f64>], nc: usize) -> Vec<Vec<f64>> { (0..nc).map(|c| rows.iter().map(|r| r.get(c).copied().unwrap_or(f64::NAN)).collect()).collect() }
fn names(p: &str, n: usize) -> Vec<String> { (1..=n).map(|i| format!("{p}{i}")).collect() }

// ---------- loader 8 dataset ----------
fn ds1(r: &Path) -> Ds { // Calibration chemicals (txt spasi, 41 sensor + env)
    let d = find(r, "Calibration").join("data/dataset/jiaozhdf");
    let mut f: Vec<_> = fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).collect(); f.sort();
    let pick = [0, f.len() / 2, f.len() - 1];
    let mut s = vec![];
    for &i in &pick {
        let txt = String::from_utf8_lossy(&fs::read(&f[i]).unwrap()).to_string();
        let rows: Vec<Vec<f64>> = txt.lines().filter_map(|l| { let t: Vec<&str> = l.split_whitespace().collect(); if t.len() >= 51 { Some(t[5..51].iter().map(|x| pf(x)).collect()) } else { None } }).collect();
        let st = f[i].file_stem().unwrap().to_string_lossy().to_string();
        let p: Vec<&str> = st.split('-').collect();
        s.push(Sample { label: format!("{} {}", p[1], p[2]), ch: transpose(&rows, 46) });
    }
    Ds { name: "1. Calibration chemicals (silhouette)", src: "txt, 46 kanal, 3 file", chn: names("c", 46), s, by_pts: false }
}
fn ds2(r: &Path) -> Ds { // Beef cuts (xlsx, 12 sheet)
    let p = find(r, "Dataset for electronic nose").join("e-nose_dataset_12_beef_cuts.xlsx");
    let mut wb = open_workbook_auto(p).unwrap();
    let mut s = vec![]; let mut chn = vec![];
    for n in wb.sheet_names().to_vec() {
        let rg = wb.worksheet_range(&n).unwrap();
        let mut it = rg.rows();
        let h = it.next().unwrap();
        if chn.is_empty() { chn = h[3..].iter().map(|c| c.to_string()).collect(); }
        let rows: Vec<Vec<f64>> = it.map(|r| r[3..].iter().map(num).collect()).collect();
        s.push(Sample { label: n, ch: transpose(&rows, chn.len()) });
    }
    Ds { name: "2. Beef cuts e-nose", src: "xlsx, 12 sheet x 11 MQ", chn, s, by_pts: false }
}
fn ds3(r: &Path) -> Ds { // MOS fruit (csv "apple1:0.182"), Apple: mq135 + mq4 + tgs2602
    let d = find(r, "MOS-Based").join("Dataset/Fruits/Apple");
    let sens = ["mq135", "mq4", "tgs2602"];
    let mut maps: Vec<BTreeMap<String, (String, Vec<f64>)>> = vec![];
    for sn in sens {
        let mut rd = csv::Reader::from_path(d.join(format!("{sn}-gas-apple.csv"))).unwrap();
        let mut m: BTreeMap<String, (String, Vec<f64>)> = BTreeMap::new();
        for rec in rd.records().flatten() {
            let v = rec.get(1).unwrap_or(""); let (k, x) = v.split_once(':').unwrap_or((v, ""));
            let e = m.entry(k.to_string()).or_insert((rec.get(4).unwrap_or("?").to_string(), vec![]));
            e.1.push(pf(x));
        }
        maps.push(m);
    }
    let mut s = vec![];
    for (k, (lab, _)) in &maps[0] {
        let vs: Vec<&Vec<f64>> = maps.iter().filter_map(|m| m.get(k).map(|e| &e.1)).collect();
        if vs.len() < 3 { continue; }
        let n = vs.iter().map(|v| v.len()).min().unwrap();
        s.push(Sample { label: lab.clone(), ch: vs.iter().map(|v| v[..n].to_vec()).collect() });
    }
    Ds { name: "3. MOS fruit (Apple)", src: "csv, MQ135 + MQ4 + TGS2602", chn: sens.iter().map(|x| x.to_string()).collect(), s, by_pts: false }
}
fn ds4(r: &Path) -> Ds { // Mixed explosives (HDF5 420x7x300)
    let d = find(r, "Mixed explosives").join("mixed_explosives_dataset");
    // HDF5 kontigu tanpa kompresi: blok float64 little-endian ada di akhir file (offset 2048 pada file ini)
    let bytes = fs::read(d.join("sensors_data_augmented.h5")).unwrap();
    let (c, t) = (7usize, 300usize);
    let lab: Vec<String> = fs::read_to_string(d.join("binary_labels_augmented.txt")).unwrap().split_whitespace().map(String::from).collect();
    let n = lab.len(); let off = bytes.len() - n * c * t * 8;
    let raw: Vec<f64> = bytes[off..].chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    let s = (0..n).map(|i| Sample { label: lab.get(i).cloned().unwrap_or("?".into()), ch: (0..c).map(|k| raw[(i * c + k) * t..(i * c + k + 1) * t].to_vec()).collect() }).collect();
    Ds { name: "4. Mixed explosives", src: "HDF5 (dibaca langsung), 420 x 7 x 300", chn: names("s", c), s, by_pts: false }
}
fn ds5(r: &Path) -> Ds { // Spiking NN vapor (xlsx 56 kolom: 8 IDA x 7 sensor)
    let d = find(r, "Multi-Task");
    let p = fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().map_or(false, |e| e == "xlsx")).unwrap();
    let mut wb = open_workbook_auto(p).unwrap();
    let rg = wb.worksheet_range("Raw Data").unwrap();
    let rows: Vec<&[Data]> = rg.rows().collect();
    let (mut g, mut chn) = (String::new(), vec![]);
    for c in 0..rows[0].len() { let h = rows[0][c].to_string(); if !h.is_empty() { g = h; } chn.push(format!("{} {}", g, rows[1][c])); }
    let data: Vec<Vec<f64>> = rows[2..].iter().map(|r| r.iter().map(num).collect()).collect();
    Ds { name: "5. Spiking NN vapor", src: "xlsx, 56 kanal x 3799", s: vec![Sample { label: "rekaman".into(), ch: transpose(&data, chn.len()) }], chn, by_pts: true }
}
fn ds6(r: &Path) -> Ds { // NH3/H2 mixture (csv 52535 baris)
    let p = find(r, "NH3H2").join("Private Dataset mix NH3H2.csv");
    let mut rd = csv::Reader::from_path(p).unwrap();
    let mut g: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for rec in rd.records().flatten() { g.entry(rec.get(12).unwrap_or("?").to_string()).or_default().push((0..10).map(|i| pf(rec.get(i).unwrap_or(""))).collect()); }
    let s = g.into_iter().map(|(k, v)| Sample { label: format!("label {k}"), ch: transpose(&v, 10) }).collect();
    Ds { name: "6. NH3 + H2 mixture", src: "csv, 10 fitur, 52535 baris", chn: names("f", 10), s, by_pts: true }
}
fn ds7(r: &Path) -> Ds { // Staircase thermal modulation (xlsx 99 x 450)
    let d = find(r, "Staircase");
    let rd = |n: &str| { let mut wb = open_workbook_auto(d.join(n)).unwrap(); let nm = wb.sheet_names()[0].clone(); wb.worksheet_range(&nm).unwrap().rows().map(|r| r.iter().map(num).collect::<Vec<f64>>()).collect::<Vec<_>>() };
    let (x, l) = (rd("data.xlsx"), rd("label.xlsx"));
    let s = x.into_iter().enumerate().map(|(i, v)| Sample { label: format!("kelas {}", l.get(i).and_then(|r| r.first()).copied().unwrap_or(f64::NAN)), ch: vec![v] }).collect();
    Ds { name: "7. Staircase thermal modulation", src: "xlsx, 99 x 450", chn: vec!["resp".into()], s, by_pts: false }
}
fn ds8(r: &Path) -> Ds { // Pork adulteration (420 csv kecil, tanpa header)
    let d = find(r, "The dataset for pork").join("Data_Pork_Adulteration");
    let mut f: Vec<_> = fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).collect(); f.sort();
    let mut s = vec![];
    for p in f {
        let mut rd = csv::ReaderBuilder::new().has_headers(false).flexible(true).from_path(&p).unwrap();
        let rows: Vec<Vec<f64>> = rd.records().flatten().map(|r| r.iter().map(pf).collect()).collect();
        let st = p.file_stem().unwrap().to_string_lossy().to_string();
        s.push(Sample { label: format!("{}%", st[1..4].trim_start_matches('0').to_string() + if &st[1..4] == "000" { "0" } else { "" }), ch: transpose(&rows, 10) });
    }
    let mut chn = names("gas", 8); chn.push("suhu".into()); chn.push("RH".into());
    Ds { name: "8. Pork adulteration", src: "420 csv, 8 gas + suhu + RH", chn, s, by_pts: false }
}

// ---------- 1. pembersihan ----------
fn fill(x: &mut [f64]) -> usize {
    let bad = x.iter().filter(|v| !v.is_finite()).count();
    if bad == 0 { return 0; }
    let ok: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite()).collect();
    if ok.is_empty() { x.iter_mut().for_each(|v| *v = 0.0); return bad; }
    for i in 0..x.len() {
        if x[i].is_finite() { continue; }
        let p = ok.iter().rev().find(|&&j| j < i); let n = ok.iter().find(|&&j| j > i);
        x[i] = match (p, n) { (Some(&a), Some(&b)) => x[a] + (x[b] - x[a]) * (i - a) as f64 / (b - a) as f64, (Some(&a), None) => x[a], (None, Some(&b)) => x[b], _ => 0.0 };
    }
    bad
}
fn hampel(x: &mut Vec<f64>) -> usize { // jendela 7, ambang 6 x MAD tersakala
    let n = x.len(); if n < 7 { return 0; }
    let src = x.clone(); let mut c = 0;
    for i in 0..n {
        let a = i.saturating_sub(3).min(n - 7);
        let mut w = [0.0; 7]; w.copy_from_slice(&src[a..a + 7]);
        let m = med(&mut w);
        let mut d = [0.0; 7]; for k in 0..7 { d[k] = (w[k] - m).abs(); }
        let mad = med(&mut d);
        if mad > 0.0 && (src[i] - m).abs() > 6.0 * 1.4826 * mad { x[i] = m; c += 1; }
    }
    c
}
fn clean(mut ds: Ds) -> (Ds, Rep) {
    let mut r = Rep { samples: ds.s.len(), ch_in: ds.chn.len(), ..Default::default() };
    for s in ds.s.iter_mut() {
        let n = s.ch.iter().map(|c| c.len()).min().unwrap_or(0);
        r.pts_in += n * s.ch.len();
        for c in s.ch.iter_mut() { c.truncate(n); r.nan += fill(c); r.outl += hampel(c); }
        for t in 1..n { if s.ch.iter().all(|c| c[t] == c[t - 1]) { r.dup += 1; } }
    }
    let keep: Vec<bool> = (0..ds.chn.len()).map(|k| {
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for s in &ds.s { for &v in &s.ch[k] { lo = lo.min(v); hi = hi.max(v); } }
        hi > lo
    }).collect();
    r.dropped = ds.chn.iter().zip(&keep).filter(|(_, k)| !**k).map(|(n, _)| n.clone()).collect();
    for s in ds.s.iter_mut() { let mut i = 0; s.ch.retain(|_| { i += 1; keep[i - 1] }); }
    let mut i = 0; ds.chn.retain(|_| { i += 1; keep[i - 1] });
    r.ch_out = ds.chn.len();
    (ds, r)
}

// ---------- 2. olah dataset: normalisasi min-max global per kanal + statistik ----------
fn normalize(ds: &mut Ds) -> Vec<(String, f64, f64, f64, f64)> {
    let mut st = vec![];
    for k in 0..ds.chn.len() {
        let (mut lo, mut hi, mut sum, mut sq, mut n) = (f64::MAX, f64::MIN, 0.0, 0.0, 0.0);
        for s in &ds.s { for &v in &s.ch[k] { lo = lo.min(v); hi = hi.max(v); sum += v; sq += v * v; n += 1.0; } }
        let m = sum / n; st.push((ds.chn[k].clone(), m, (sq / n - m * m).max(0.0).sqrt(), lo, hi));
        for s in ds.s.iter_mut() { for v in s.ch[k].iter_mut() { *v = (*v - lo) / (hi - lo); } }
    }
    st
}
fn classes(ds: &Ds) -> Vec<(String, usize)> {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for s in &ds.s { *m.entry(s.label.clone()).or_default() += if ds.by_pts { s.ch[0].len() } else { 1 }; }
    m.into_iter().collect()
}

// ---------- 3. olah sinyal: smoothing, baseline, respons, FFT, SNR ----------
fn smooth(x: &[f64], w: usize) -> Vec<f64> { (0..x.len()).map(|i| { let a = i.saturating_sub(w / 2); let b = (i + w / 2 + 1).min(x.len()); x[a..b].iter().sum::<f64>() / (b - a) as f64 }).collect() }
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len(); let mut j = 0;
    for i in 1..n { let mut b = n >> 1; while j & b != 0 { j ^= b; b >>= 1; } j ^= b; if i < j { re.swap(i, j); im.swap(i, j); } }
    let mut l = 2;
    while l <= n {
        let a = -2.0 * std::f64::consts::PI / l as f64;
        for s in (0..n).step_by(l) { for k in 0..l / 2 {
            let (c, sn) = ((a * k as f64).cos(), (a * k as f64).sin());
            let (i, jj) = (s + k, s + k + l / 2);
            let (tr, ti) = (re[jj] * c - im[jj] * sn, re[jj] * sn + im[jj] * c);
            re[jj] = re[i] - tr; im[jj] = im[i] - ti; re[i] += tr; im[i] += ti;
        } }
        l <<= 1;
    }
}
fn var(x: &[f64]) -> f64 { let m = x.iter().sum::<f64>() / x.len() as f64; x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64 }
fn respond(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let sm = smooth(x, 5); let nb = (x.len() / 20).max(3).min(x.len());
    let base = sm[..nb].iter().sum::<f64>() / nb as f64;
    (sm.clone(), sm.iter().map(|v| v - base).collect())
}
fn signal(ds: &Ds) -> Sig {
    let mut g = Sig { ch: ds.chn[0].clone(), ..Default::default() };
    let (mut nv, mut vm, mut tp, mut ar, mut sn) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let step = (ds.s.len() / 100).max(1);
    for s in ds.s.iter().step_by(step) {
        let x = &s.ch[0]; let (sm, rs) = respond(x);
        let (ip, mx) = rs.iter().enumerate().fold((0, f64::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
        let noise: Vec<f64> = x.iter().zip(&sm).map(|(a, b)| a - b).collect();
        let (vs, vn) = (var(&sm), var(&noise));
        vm += mx; tp += ip as f64 / x.len() as f64; ar += rs.iter().sum::<f64>() / x.len() as f64;
        sn += if vn > 1e-18 && vs > 0.0 { 10.0 * (vs / vn).log10() } else { 60.0 }; nv += 1.0;
    }
    g.vmax = vm / nv; g.tpk = tp / nv; g.area = ar / nv; g.snr = sn / nv;
    let x = &ds.s[0].ch[0]; let (sm, rs) = respond(x);
    let n = x.len().min(4096).next_power_of_two() / if x.len().min(4096).is_power_of_two() { 1 } else { 2 };
    let m = rs[..n].iter().sum::<f64>() / n as f64;
    let mut re: Vec<f64> = (0..n).map(|i| (rs[i] - m) * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())).collect();
    let mut im = vec![0.0; n]; fft(&mut re, &mut im);
    g.spec = (0..n / 2).map(|i| (re[i] * re[i] + im[i] * im[i]).sqrt() / n as f64).collect();
    g.peak = g.spec.iter().enumerate().skip(1).fold((0, 0.0), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as f64 / n as f64;
    g.raw = x.clone(); g.sm = sm; g.resp = rs; g
}

// ---------- dashboard HTML ----------
fn plot(l: &[(&Vec<f64>, &str)]) -> String {
    let (w, h) = (640.0, 190.0);
    let (lo, hi) = l.iter().flat_map(|(v, _)| v.iter()).fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    let rg = if hi > lo { hi - lo } else { 1.0 };
    let mut s = format!("<svg viewBox=\"0 0 {w} {h}\" role=\"img\"><line x1=\"0\" y1=\"{h}\" x2=\"{w}\" y2=\"{h}\" class=\"ax\"/>");
    for (v, c) in l {
        let st = (v.len() / 400).max(1);
        let pts: Vec<String> = v.iter().enumerate().step_by(st).map(|(i, &y)| format!("{:.1},{:.1}", i as f64 / (v.len() - 1).max(1) as f64 * w, h - 6.0 - (y - lo) / rg * (h - 12.0))).collect();
        s += &format!("<polyline class=\"{c}\" points=\"{}\"/>", pts.join(" "));
    }
    s + &format!("<text x=\"4\" y=\"12\" class=\"tx\">{:.3}</text><text x=\"4\" y=\"{}\" class=\"tx\">{:.3}</text></svg>", hi, h - 8.0, lo)
}
const CSS: &str = ":root{--bg:#f6f7f9;--fg:#1b1f24;--card:#fff;--mut:#667085;--bd:#e3e6ea;--c1:#98a2b3;--c2:#2563eb;--c3:#d9480f;--ok:#15803d;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0f1318;--fg:#e8eaed;--card:#181d24;--mut:#98a2b3;--bd:#2a313b;--c1:#6b7685;--c2:#60a5fa;--c3:#fb923c;--ok:#4ade80}}
:root[data-theme=dark]{--bg:#0f1318;--fg:#e8eaed;--card:#181d24;--mut:#98a2b3;--bd:#2a313b;--c1:#6b7685;--c2:#60a5fa;--c3:#fb923c;--ok:#4ade80}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;padding:20px;max-width:1100px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}p.s{color:var(--mut);margin:0 0 16px}
.k{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.c{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 14px}
.k b{display:block;font-size:22px}.k span,.m{color:var(--mut);font-size:12px}.w{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--bd);border-radius:10px}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--bd);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:12px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}svg{width:100%;height:auto;display:block}.ax{stroke:var(--bd)}.tx{fill:var(--mut);font-size:10px}
polyline{fill:none;stroke-width:1.4}.l1{stroke:var(--c1)}.l2{stroke:var(--c2)}.l3{stroke:var(--c3)}.bar{height:8px;border-radius:4px;background:var(--c2);display:inline-block;vertical-align:middle}.ok{color:var(--ok)}.fg{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:8px}.f{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:6px}.f .m{font-size:11px;min-height:30px}.sl{stroke:var(--c2);stroke-width:1.3}.dt{fill:var(--c3)}h3{font-size:14px;margin:18px 0 6px}select{padding:6px 8px;border-radius:8px;background:var(--card);color:var(--fg);border:1px solid var(--bd)}";
fn f(v: f64) -> String { if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-2) { format!("{:.2e}", v) } else { format!("{:.3}", v) } }


// ---------- LAB SINYAL (materi PDF: sinyal dasar, operasi dasar, konvolusi) ----------
fn resample(x: &[f64], n: usize) -> Vec<f64> {
    if x.len() < 2 { return vec![x.first().copied().unwrap_or(0.0); n]; }
    (0..n).map(|i| { let p = i as f64 * (x.len() - 1) as f64 / (n - 1) as f64; let a = p.floor() as usize; let b = (a + 1).min(x.len() - 1); let f = p - a as f64; x[a] * (1.0 - f) + x[b] * f }).collect()
}
fn conv(x: &[f64], h: &[f64]) -> Vec<f64> { let mut y = vec![0.0; x.len() + h.len() - 1]; for (i, &a) in x.iter().enumerate() { for (j, &b) in h.iter().enumerate() { y[i + j] += a * b; } } y }
fn maxerr(a: &[f64], b: &[f64]) -> f64 { (0..a.len().max(b.len())).map(|i| (a.get(i).copied().unwrap_or(0.0) - b.get(i).copied().unwrap_or(0.0)).abs()).fold(0.0, f64::max) }
fn fig(t: &str, n0: i32, y: &[f64]) -> String {
    let (w, h) = (300.0, 110.0);
    let lo = y.iter().cloned().fold(0.0f64, f64::min); let hi = y.iter().cloned().fold(0.0f64, f64::max);
    let rg = if hi > lo { hi - lo } else { 1.0 };
    let py = |v: f64| 8.0 + (hi - v) / rg * (h - 24.0); let z = py(0.0); let n = y.len().max(2);
    let mut s = format!("<div class=f><div class=m>{t}</div><svg viewBox=\"0 0 {w} {h}\"><line x1=0 y1={z:.1} x2={w} y2={z:.1} class=ax />");
    for (i, &v) in y.iter().enumerate() {
        let x = 6.0 + i as f64 / (n - 1) as f64 * (w - 12.0);
        s += &format!("<line x1={x:.1} y1={z:.1} x2={x:.1} y2={:.1} class=sl />", py(v));
        if y.len() <= 64 { s += &format!("<circle cx={x:.1} cy={:.1} r=1.8 class=dt />", py(v)); }
    }
    s + &format!("<text x=4 y={} class=tx>n={}..{}</text></svg></div>", h - 4.0, n0, n0 + y.len() as i32 - 1)
}
fn lsq_r2(cols: &[Vec<f64>], y: &[f64]) -> f64 {
    let k = cols.len(); let mut a = vec![vec![0.0; k + 1]; k];
    for i in 0..k { for j in 0..k { a[i][j] = cols[i].iter().zip(&cols[j]).map(|(p, q)| p * q).sum(); } a[i][k] = cols[i].iter().zip(y).map(|(p, q)| p * q).sum(); }
    for i in 0..k {
        let mut p = i; for r in i + 1..k { if a[r][i].abs() > a[p][i].abs() { p = r; } }
        a.swap(i, p); let d = a[i][i]; if d.abs() < 1e-12 { return 0.0; }
        for j in i..=k { a[i][j] /= d; }
        for r in 0..k { if r != i { let f = a[r][i]; for j in i..=k { let v = a[i][j]; a[r][j] -= f * v; } } }
    }
    let beta: Vec<f64> = (0..k).map(|i| a[i][k]).collect();
    let my = y.iter().sum::<f64>() / y.len() as f64; let sst: f64 = y.iter().map(|v| (v - my).powi(2)).sum();
    let sse: f64 = (0..y.len()).map(|t| { let p: f64 = (0..k).map(|i| beta[i] * cols[i][t]).sum(); (y[t] - p).powi(2) }).sum();
    if sst < 1e-18 { 0.0 } else { (1.0 - sse / sst).max(0.0) }
}
fn basis_fit(x: &[f64], peak: f64) -> ([f64; 4], f64) { // R2 terhadap step, ramp, parabolik, sinus + rasio noise
    let n = x.len().min(4096); let x = &x[..n];
    let t: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect(); let one = vec![1.0; n];
    let ramp = lsq_r2(&[one.clone(), t.clone()], x);
    let par = lsq_r2(&[one.clone(), t.clone(), t.iter().map(|v| v * v).collect()], x);
    let w = 2.0 * std::f64::consts::PI * peak;
    let sine = lsq_r2(&[one.clone(), (0..n).map(|i| (w * i as f64).sin()).collect(), (0..n).map(|i| (w * i as f64).cos()).collect()], x);
    let st = (1..n).step_by((n / 60).max(1)).map(|t0| lsq_r2(&[one.clone(), (0..n).map(|i| if i >= t0 { 1.0 } else { 0.0 }).collect()], x)).fold(0.0, f64::max);
    let sm = smooth(x, 5); let nz: Vec<f64> = x.iter().zip(&sm).map(|(a, b)| a - b).collect();
    ([st, ramp, par, sine], var(&nz) / var(x).max(1e-18))
}
fn lab(ds: &Ds, sg: &Sig) -> (String, String) {
    let n = 48usize; let s0 = &ds.s[0];
    let x = resample(&s0.ch[0], n);
    let x2 = if s0.ch.len() > 1 { resample(&s0.ch[1], n) } else { (0..n).map(|i| 1.0 - (2.0 * i as f64 / (n - 1) as f64 - 1.0).abs()).collect() };
    let nm = if s0.ch.len() > 1 { format!("kanal {}", ds.chn[1]) } else { "gelombang segitiga (dataset hanya 1 kanal)".into() };
    let mut o = format!("<p class=m>Sinyal x[n]: kanal {} sampel 0 (ternormalisasi), diringkas ke {n} titik. x2[n]: {nm}.</p><h3>A. Operasi dasar</h3><div class=fg>", ds.chn[0]);
    let add: Vec<f64> = x.iter().zip(&x2).map(|(a, b)| a + b).collect(); let sub: Vec<f64> = x.iter().zip(&x2).map(|(a, b)| a - b).collect(); let mul: Vec<f64> = x.iter().zip(&x2).map(|(a, b)| a * b).collect();
    let comb: Vec<f64> = (0..n).map(|i| if i % 4 == 0 { x[i] } else { 0.0 }).collect();
    let rev: Vec<f64> = x.iter().rev().cloned().collect();
    o += &fig("x[n]", 0, &x); o += &fig("x2[n]", 0, &x2);
    o += &fig("Penjumlahan x+x2", 0, &add); o += &fig("Pengurangan x-x2", 0, &sub); o += &fig("Perkalian x.x2", 0, &mul);
    o += &fig("Sampling: x[n] dikali comb(4)", 0, &comb); o += &fig("Sampling x[4n]", 0, &(0..n / 4).map(|i| x[4 * i]).collect::<Vec<_>>());
    o += &fig("Time scaling x[2n] (kompresi)", 0, &(0..n / 2).map(|i| x[2 * i]).collect::<Vec<_>>());
    o += &fig("Time shift x[n-5] (tunda)", 5, &x); o += &fig("Time shift x[n+5] (maju)", -5, &x);
    o += &fig("Time reversal x[-n]", -(n as i32 - 1), &rev); o += &fig("Amplitude scaling 2.x[n]", 0, &x.iter().map(|v| 2.0 * v).collect::<Vec<_>>());
    o += "</div><h3>B. Respons impuls umum: y = x * h</h3><div class=fg>";
    let imp = |v: &[(usize, f64)]| { let mut h = vec![0.0; 5]; for &(i, a) in v { h[i] += a; } h };
    let cases: [(&str, Vec<(usize, f64)>); 4] = [("Identitas", vec![(0, 1.0)]), ("Penguat 1.6", vec![(0, 1.6)]), ("Shift 4", vec![(4, 1.0)]), ("Echo 0.6 @4", vec![(0, 1.0), (4, 0.6)])];
    for (nmc, v) in cases.iter() {
        let h = imp(v); let y = conv(&x, &h);
        let extra = if *nmc == "Identitas" { format!(" (galat vs x: {:.0e})", maxerr(&y[..n], &x)) } else { String::new() };
        o += &fig(&format!("h[n]: {nmc}"), 0, &h); o += &fig(&format!("y = x*h{extra}"), 0, &y);
    }
    let lp: Vec<f64> = { let l: Vec<f64> = (0..15).map(|i| (std::f64::consts::PI * (i + 1) as f64 / 16.0).sin()).collect(); let s: f64 = l.iter().sum(); l.iter().map(|v| v / s).collect() };
    let mut hp: Vec<f64> = lp.iter().map(|v| -v).collect(); hp[7] += 1.0;
    o += "</div><h3>C. Filter lewat konvolusi</h3><div class=fg>";
    o += &fig("h[n] low-pass (15 tap)", 0, &lp); o += &fig("y = x*low-pass (halus)", 0, &conv(&x, &lp));
    o += &fig("h[n] high-pass (delta - low-pass)", 0, &hp); o += &fig("y = x*high-pass (variasi cepat)", 0, &conv(&x, &hp));
    let h2 = imp(&[(0, 1.0), (4, 0.6)]);
    let comm = maxerr(&conv(&x, &lp), &conv(&lp, &x));
    let assoc = maxerr(&conv(&conv(&x, &lp), &h2), &conv(&x, &conv(&lp, &h2)));
    let m = lp.len().max(h2.len()); let hs: Vec<f64> = (0..m).map(|i| lp.get(i).copied().unwrap_or(0.0) + h2.get(i).copied().unwrap_or(0.0)).collect();
    let (a1, a2) = (conv(&x, &lp), conv(&x, &h2)); let sum12: Vec<f64> = (0..a1.len().max(a2.len())).map(|i| a1.get(i).copied().unwrap_or(0.0) + a2.get(i).copied().unwrap_or(0.0)).collect();
    let dist = maxerr(&conv(&x, &hs), &sum12);
    o += &format!("</div><h3>D. Sifat konvolusi (galat maksimum, numerik)</h3><div class=w><table><tr><th>Komutatif x*h = h*x<th>Asosiatif (x*h1)*h2 = x*(h1*h2)<th>Distributif x*(h1+h2) = x*h1 + x*h2</tr><tr><td>{comm:.1e}<td>{assoc:.1e}<td>{dist:.1e}</tr></table></div><p class=m>h1 = low-pass 15 tap, h2 = echo.</p>");
    let mean = x.iter().sum::<f64>() / n as f64; let xc: Vec<f64> = x[..9].iter().map(|v| (v - mean) * 4.0).collect(); let h4 = [1.0, -0.5, -0.3, -0.1];
    o += "<h3>E. Sisi input: tiap x[k] menyumbang x[k].h[n-k]</h3><div class=fg>";
    for k in 0..9 { let mut c = vec![0.0; 12]; for j in 0..4 { c[k + j] = xc[k] * h4[j]; } o += &fig(&format!("kontribusi x[{k}] h[n-{k}]"), 0, &c); }
    let y = conv(&xc, &h4); o += &fig("y[n] = jumlah semua kontribusi", 0, &y); o += &fig("x[n] (9 titik, pusat nol)", 0, &xc); o += &fig("h[n] = [1, -0.5, -0.3, -0.1]", 0, &h4);
    let terms: Vec<String> = (0..4).map(|k| format!("x[{k}].h[{}] = {:.3}", 3 - k, xc[k] * h4[3 - k])).collect();
    o += &format!("</div><h3>F. Sisi output: y[3] dikumpulkan dari beberapa titik input</h3><p class=m>{} &rarr; y[3] = {:.3}</p>", terms.join(" + "), y[3]);
    let (r, nz) = basis_fit(&sg.resp, sg.peak);
    let names = ["step", "ramp", "parabolik", "sinus"]; let bi = (0..4).fold(0, |b, i| if r[i] > r[b] { i } else { b });
    let cls = if r[bi] > 0.8 { "deterministik" } else if nz > 0.3 { "acak (stokastik)" } else { "campuran" };
    let row = format!("<tr><td>{}<td>{:.2}<td>{:.2}<td>{:.2}<td>{:.2}<td>{}<td>{:.3}<td>{cls}</tr>", ds.name, r[0], r[1], r[2], r[3], names[bi], nz);
    (o, row)
}
fn gallery() -> String {
    let n = 100; let t = |i: usize| i as f64 / 50.0; let pi2 = 2.0 * std::f64::consts::PI;
    let sin: Vec<f64> = (0..n).map(|i| (pi2 * 2.0 * t(i)).sin()).collect();
    let items: Vec<(&str, Vec<f64>)> = vec![
        ("Sine: x(t)=A sin(2 pi f t + phi)", sin.clone()),
        ("Cosine: x(t)=A cos(2 pi f t + phi)", (0..n).map(|i| (pi2 * 2.0 * t(i)).cos()).collect()),
        ("Square: +A / -A tiap T/2", sin.iter().map(|v| if *v >= 0.0 { 1.0 } else { -1.0 }).collect()),
        ("Triangle: ramp naik-turun linear", sin.iter().map(|v| 2.0 / std::f64::consts::PI * v.asin()).collect()),
        ("Sawtooth: 2A/T (t - floor(t/T) T) - A", (0..n).map(|i| { let p = t(i) / 0.5; 2.0 * (p - p.floor()) - 1.0 }).collect()),
        ("Impulse: delta[n], energi di n=0", (0..n).map(|i| if i == 10 { 1.0 } else { 0.0 }).collect()),
        ("Step: u(t)=0 untuk t<0, 1 untuk t>=0", (0..n).map(|i| if i >= 20 { 1.0 } else { 0.0 }).collect()),
        ("Ramp: r(t)=a t u(t)", (0..n).map(|i| if i >= 20 { (i - 20) as f64 * 0.025 } else { 0.0 }).collect()),
        ("Parabolic: p(t)=a t^2/2 u(t)", (0..n).map(|i| if i >= 20 { ((i - 20) as f64).powi(2) * 0.0003 } else { 0.0 }).collect()),
    ];
    let mut s = String::from("<div class=fg>");
    for (t, v) in &items { s += &format!("<div class=f><div class=m>{t}</div>{}</div>", plot(&[(v, "l2")])); }
    s + "</div>"
}

fn find_opt(root: &Path, pre: &str) -> Option<PathBuf> { fs::read_dir(root).ok()?.flatten().map(|e| e.path()).find(|p| p.is_dir() && p.file_name().map_or(false, |n| n.to_string_lossy().starts_with(pre))) }
fn locate(base: &Path) -> Option<PathBuf> {
    fn go(p: &Path, d: u32) -> Option<PathBuf> {
        if find_opt(p, "Calibration").is_some() { return Some(p.to_path_buf()); }
        if d == 0 { return None; }
        fs::read_dir(p).ok()?.flatten().map(|e| e.path()).filter(|q| q.is_dir()).find_map(|q| go(&q, d - 1))
    }
    go(base, 3)
}
fn pause() { #[cfg(windows)] { eprintln!("Tekan Enter untuk keluar..."); let _ = std::io::stdin().read_line(&mut String::new()); } }
fn main() {
    let a: Vec<String> = env::args().collect();
    let exe_dir = env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    let root = match a.get(1) { Some(p) => PathBuf::from(p), None => locate(&exe_dir).or_else(|| locate(&env::current_dir().unwrap_or_default())).unwrap_or(exe_dir.join("Datasets")) };
    if !root.exists() || find_opt(&root, "Calibration").is_none() { eprintln!("Dataset belum ditemukan di: {}\nPindahkan 8 folder dataset (Calibration..., Dataset for electronic nose..., MOS-Based..., dst) ke folder Datasets di samping enose.exe, lalu jalankan lagi.\nPastikan zip paket ini sudah di-EKSTRAK, bukan dijalankan dari dalam zip.", root.display()); pause(); return; }
    let out_s = a.get(2).cloned().unwrap_or_else(|| exe_dir.join("dashboard.html").to_string_lossy().to_string());
    let out = out_s.as_str();
    let loaders: [fn(&Path) -> Ds; 8] = [ds1, ds2, ds3, ds4, ds5, ds6, ds7, ds8];
    let (mut t1, mut t2, mut t3, mut cards) = (String::new(), String::new(), String::new(), String::new());
    let (mut labs, mut opts, mut fits) = (String::new(), String::new(), String::new());
    let (mut tin, mut tnan, mut toutl, mut tdrop) = (0usize, 0usize, 0usize, 0usize);
    for (idx, l) in loaders.iter().enumerate() {
        let raw = l(&root); let (name, src) = (raw.name, raw.src);
        eprintln!("[bersih] {name}");
        let (mut ds, r) = clean(raw);
        let stats = normalize(&mut ds); let cl = classes(&ds); let sg = signal(&ds);
        let (lh, fr) = lab(&ds, &sg); fits += &fr; opts += &format!("<option value=d{idx}>{name}</option>"); labs += &format!("<section class=lab id=d{idx}><h2>{name}</h2>{lh}</section>");
        tin += r.pts_in; tnan += r.nan; toutl += r.outl; tdrop += r.dropped.len();
        let pct = |x: usize| 100.0 * x as f64 / r.pts_in.max(1) as f64;
        t1 += &format!("<tr><td>{name}<br><span class=m>{src}</span></td><td>{}</td><td>{} &rarr; {}</td><td>{}</td><td>{} ({:.2}%)</td><td>{} ({:.2}%)</td><td>{}</td></tr>",
            r.samples, r.ch_in, r.ch_out, r.pts_in, r.nan, pct(r.nan), r.outl, pct(r.outl), r.dup);
        let mx = cl.iter().map(|c| c.1).max().unwrap_or(1);
        let cs: String = cl.iter().take(6).map(|(k, n)| format!("{k}: {n} <span class=bar style=\"width:{}px\"></span>", 60 * n / mx)).collect::<Vec<_>>().join("<br>");
        let st: String = stats.iter().take(3).map(|s| format!("{} &mu;={} &sigma;={}", s.0, f(s.1), f(s.2))).collect::<Vec<_>>().join("<br>");
        let drop = if r.dropped.is_empty() { "-".to_string() } else { format!("{} kanal konstan dibuang", r.dropped.len()) };
        t2 += &format!("<tr><td>{name}</td><td style=\"text-align:left\">{cs}</td><td style=\"text-align:left\">{st}<br><span class=m>kanal dari {}, rentang [{}, {}]</span></td><td>{drop}</td></tr>", ds.chn.len(), f(stats[0].3), f(stats[0].4));
        t3 += &format!("<tr><td>{name}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.1} dB</td><td>{:.4}</td></tr>", sg.ch, f(sg.vmax), f(sg.tpk), f(sg.area), sg.snr, sg.peak);
        cards += &format!("<div class=c><b>{name}</b><div class=m>kanal {} &middot; sampel 0 (ternormalisasi) &middot; abu = mentah, biru = smoothing, oranye = respons terhadap baseline</div>{}<div class=m>Spektrum FFT (window Hann), puncak {:.4} siklus/sampel</div>{}</div>",
            sg.ch, plot(&[(&sg.raw, "l1"), (&sg.sm, "l2"), (&sg.resp, "l3")]), sg.peak, plot(&[(&sg.spec, "l2")]));
    }
    let gal = gallery();
    let html = format!("<!doctype html><html lang=id><head><meta charset=utf-8><meta name=viewport content=\"width=device-width, initial-scale=1, viewport-fit=cover\"><title>Dashboard Pembersihan &amp; Olah Sinyal E-nose</title><style>{CSS}</style></head><body>
<h1>Dashboard E-nose: pembersihan, olah dataset, olah sinyal</h1><p class=s>8 dataset &middot; pipeline Rust (calamine, csv, hdf5) &middot; urutan: bersih &rarr; normalisasi &rarr; sinyal</p>
<div class=k><div class=c><b>8</b><span>dataset diuji</span></div><div class=c><b>{tin}</b><span>titik data diperiksa</span></div><div class=c><b>{tnan}</b><span>nilai hilang diinterpolasi</span></div><div class=c><b>{toutl}</b><span>outlier diganti (Hampel)</span></div><div class=c><b>{tdrop}</b><span>kanal konstan dibuang</span></div></div>
<h2>1. Pembersihan data</h2><p class=s>Interpolasi linear untuk NaN/kosong, filter Hampel (jendela 7, ambang 6 MAD) untuk outlier, buang kanal konstan, hitung baris duplikat berurutan.</p>
<div class=w><table><tr><th>Dataset<th>Sampel<th>Kanal<th>Titik<th>NaN diisi<th>Outlier diganti<th>Baris duplikat</tr>{t1}</table></div>
<h2>2. Olah dataset</h2><p class=s>Normalisasi min-max global per kanal, distribusi kelas, dan statistik kanal (nilai asli setelah dibersihkan).</p>
<div class=w><table><tr><th>Dataset<th>Distribusi kelas (maks 6)<th>Statistik kanal (3 pertama)<th>Catatan</tr>{t2}</table></div>
<h2>3. Olah sinyal</h2><p class=s>Smoothing moving average (5), pengurangan baseline (5% awal), fitur respons, SNR, dan FFT. Fitur dirata-rata dari maks 100 sampel pada kanal pertama.</p>
<div class=w><table><tr><th>Dataset<th>Kanal<th>Respons maks<th>Waktu puncak (rel.)<th>Area rata-rata<th>SNR<th>Puncak FFT (siklus/sampel)</tr>{t3}</table></div>
<h2>Plot sinyal</h2><div class=g>{cards}</div>
<h2>4. Lab sinyal dasar (materi minggu 2)</h2><p class=s>Sembilan bentuk sinyal dasar yang dibangkitkan oleh program.</p>{gal}
<h2>5. Kecocokan sinyal dataset dengan bentuk dasar</h2><p class=s>R&sup2; fit kuadrat terkecil terhadap step, ramp, parabolik, dan sinus (frekuensi dominan FFT), serta rasio noise (varians selisih terhadap hasil smoothing). Dihitung dari respons sampel 0, kanal pertama.</p><div class=w><table><tr><th>Dataset<th>R&sup2; step<th>R&sup2; ramp<th>R&sup2; parabolik<th>R&sup2; sinus<th>Bentuk dominan<th>Rasio noise<th>Jenis</tr>{fits}</table></div>
<h2>6. Lab operasi dan konvolusi (materi minggu 3 dan 4)</h2><p class=s>Pilih dataset:</p><p><select id=sel onchange=lab(this.value)>{opts}</select></p>{labs}
<script>function lab(v){{for(const s of document.querySelectorAll('.lab'))s.hidden=s.id!=v}}lab('d0')</script></body></html>");
    fs::write(out, html).unwrap(); eprintln!("selesai -> {out}");
    #[cfg(windows)] { let _ = std::process::Command::new("cmd").args(["/C", "start", "", out]).spawn(); }
    #[cfg(not(windows))] if a.len() < 2 { pause(); }
}
