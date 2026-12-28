// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

const SOON: Duration = Duration::from_millis(600);

/// A model directory of its own, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("atlas-one-copy-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn any() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

fn read(remote: &Remote, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    // SAFETY: `out` is writable for `len` bytes.
    unsafe { remote.read(name, offset, out.as_mut_ptr(), len) }?;
    Ok(out)
}

/// Any range arrives byte for byte, also one of several requests, also from
/// many threads at once.
#[test]
fn every_range_arrives_as_it_is_on_disk() {
    let (home, away) = (Dir::new("home"), Dir::new("away"));
    let data: Vec<u8> = (0..MAX_READ + 9000)
        .map(|i| (i * 7 + i / 4096) as u8)
        .collect();
    home.write("a.safetensors", &data);
    home.write("tensors/b.safetensors", b"inner");
    let remote = Remote::new(&away.0, serve(&home.0, any()).unwrap(), SOON);
    assert_eq!(remote.size("a.safetensors").unwrap(), data.len() as u64);
    std::thread::scope(|s| {
        for (at, len) in [
            (0, data.len()),
            (5, 1000),
            (4096, 4096),
            (data.len() - 50, 50),
            (9, 0),
        ] {
            let (remote, data) = (&remote, &data);
            s.spawn(move || {
                let got = read(remote, "a.safetensors", at as u64, len).unwrap();
                assert!(got == data[at..at + len], "{len} bytes at {at}");
            });
        }
    });
    assert_eq!(
        read(&remote, "tensors/b.safetensors", 0, 5).unwrap(),
        b"inner"
    );
    // Connections are kept, not opened for every read, until it hangs up.
    assert!((1..=5).contains(&remote.idle().len()));
    remote.hang_up();
    assert!(remote.idle().is_empty());
    assert_eq!(read(&remote, "a.safetensors", 5, 9).unwrap(), data[5..14]);
}

#[test]
fn only_a_shard_missing_here_is_asked_for() {
    let away = Dir::new("names");
    away.write("engram.safetensors", b"here");
    let remote = Remote::new(&away.0, any(), SOON);
    let name = |n: &str| remote.name_of(&away.0.join(n));
    assert_eq!(name("a.safetensors").as_deref(), Some("a.safetensors"));
    assert_eq!(name("t/a.safetensors").as_deref(), Some("t/a.safetensors"));
    assert_eq!(name("engram.safetensors"), None, "it is here");
    assert_eq!(name("config.json"), None, "not a shard");
    assert_eq!(name("../a.safetensors"), None, "not the model's");
    assert_eq!(remote.name_of(Path::new("/x/a.safetensors")), None);
}

/// The server decides for itself what it serves: nothing outside the model's
/// directory and nothing but shards, whatever is asked.
#[test]
fn nothing_but_the_models_shards_is_served() {
    let outer = Dir::new("outer");
    outer.write("secret.safetensors", b"secret");
    outer.write("model/config.json", b"{}");
    outer.write("model/a.safetensors", b"weights");
    let remote = Remote::new(
        Path::new("/away"),
        serve(&outer.0.join("model"), any()).unwrap(),
        SOON,
    );
    let absolute = outer.0.join("secret.safetensors");
    for name in [
        "../secret.safetensors",
        "x/../../secret.safetensors",
        absolute.to_str().unwrap(),
        "config.json",
        "",
    ] {
        let err = format!("{:#}", remote.size(name).unwrap_err());
        assert!(err.contains("not a shard's name"), "{name}: {err}");
        assert!(read(&remote, name, 0, 1).is_err(), "{name}");
    }
    assert_eq!(read(&remote, "a.safetensors", 0, 7).unwrap(), b"weights");
}

/// What the home cannot give is an error naming it, and the next read works.
#[test]
fn a_failed_read_names_the_shard_and_the_reason() {
    let home = Dir::new("failed");
    home.write("a.safetensors", &[1; 100]);
    let remote = Remote::new(Path::new("/away"), serve(&home.0, any()).unwrap(), SOON);
    let err = format!("{:#}", remote.size("b.safetensors").unwrap_err());
    assert!(
        err.contains("the home answered") && err.contains("b.safetensors"),
        "{err}"
    );
    let err = format!("{:#}", read(&remote, "a.safetensors", 90, 20).unwrap_err());
    assert!(err.contains("short read"), "{err}");
    let err = remote.ask(OP_READ, "a.safetensors", 0, MAX_READ + 1, |_| Ok(()));
    assert!(format!("{:#}", err.unwrap_err()).contains("in one read"));
    assert_eq!(read(&remote, "a.safetensors", 90, 10).unwrap(), [1; 10]);
}

/// A reply cut short is an error, never a tensor that is partly zeros.
#[test]
fn a_reply_cut_short_is_an_error() {
    let listener = TcpListener::bind(any()).unwrap();
    let remote = Remote::new(Path::new("/away"), listener.local_addr().unwrap(), SOON);
    std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut request = [0u8; REQUEST_HEAD + 13];
        s.read_exact(&mut request).unwrap();
        let mut head = [OK; REPLY_HEAD];
        head[1..].copy_from_slice(&100u64.to_le_bytes());
        s.write_all(&head).unwrap();
        s.write_all(&[1; 40]).unwrap();
    });
    assert!(read(&remote, "a.safetensors", 0, 100).is_err());
    assert!(remote.idle().is_empty(), "it is not used again");
}

/// Ranks start in any order: one waits for the home, but not forever.
#[test]
fn a_rank_waits_for_the_home_and_then_says_it_is_missing() {
    let home = Dir::new("late");
    home.write("a.safetensors", b"late");
    let addr = {
        let probe = TcpListener::bind(any()).unwrap();
        probe.local_addr().unwrap()
    };
    let remote = Remote::new(Path::new("/away"), addr, SOON);
    let err = format!("{:#}", remote.size("a.safetensors").unwrap_err());
    assert!(err.contains("no rank serves weights"), "{err}");
    let root = home.0.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        serve(&root, addr).unwrap();
    });
    assert_eq!(remote.size("a.safetensors").unwrap(), 4);
}

#[test]
fn weights_are_not_served_on_every_network() {
    let err = serve(Path::new("/m"), "0.0.0.0:0".parse().unwrap()).unwrap_err();
    assert!(err.to_string().contains("private link"), "{err}");
}
