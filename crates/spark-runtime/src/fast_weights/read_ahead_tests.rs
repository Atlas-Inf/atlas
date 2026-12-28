// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const SMALL: Limits = Limits {
    readers: 8,
    items: 16,
    bytes: 1 << 20,
};

/// Panics rather than hangs the suite when `f` does not return.
fn within_seconds<T: Send + 'static>(limit: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(limit))
        .expect("readers did not stop")
}

#[test]
fn reads_arrive_in_order_however_long_each_takes() {
    let mut seen = Vec::new();
    read_ahead(
        SMALL,
        256,
        |_| 4096,
        |i| {
            std::thread::sleep(Duration::from_micros((i as u64 * 37) % 300));
            Ok(i * 3)
        },
        |i, v| {
            seen.push((i, v));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen, (0..256).map(|i| (i, i * 3)).collect::<Vec<_>>());
}

#[test]
fn nothing_to_read_takes_nothing() {
    read_ahead(
        SMALL,
        0,
        |_| 0,
        |_| -> Result<()> { panic!("read") },
        |_, ()| panic!("took"),
    )
    .unwrap();
}

/// Reads overlap, but never hold more than the limits allow.
#[test]
fn reads_overlap_within_the_byte_limit() {
    let (held, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let limits = Limits {
        bytes: 4 * 1000,
        ..SMALL
    };
    read_ahead(
        limits,
        64,
        |_| 1000,
        |_| {
            most.fetch_max(held.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(1));
            Ok(())
        },
        |_, ()| {
            held.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .unwrap();
    // One more may start between a hand-over and the count above.
    let most = most.load(Ordering::SeqCst);
    assert!((2..=5).contains(&most), "{most} reads held at once");
}

/// An item over the whole byte limit is still read, on its own turn.
#[test]
fn an_item_over_the_limit_is_read() {
    let taken = within_seconds(10, || {
        let mut taken = 0;
        let limits = Limits { bytes: 10, ..SMALL };
        read_ahead(
            limits,
            5,
            |_| 100,
            Ok,
            |_, _| {
                taken += 1;
                Ok(())
            },
        )
        .unwrap();
        taken
    });
    assert_eq!(taken, 5);
}

#[test]
fn a_failed_read_is_reported_after_those_before_it() {
    let (err, taken) = within_seconds(10, || {
        let mut taken = 0;
        let r = read_ahead(
            SMALL,
            100,
            |_| 1,
            |i| match i {
                7 => bail!("bad sector"),
                _ => Ok(()),
            },
            |_, ()| {
                taken += 1;
                Ok(())
            },
        );
        (r.unwrap_err().to_string(), taken)
    });
    assert_eq!((err.as_str(), taken), ("bad sector", 7));
}

/// An upload failing midway leaves readers waiting on the limits; it must
/// free and join them all.
#[test]
fn a_failed_take_stops_every_reader() {
    let err = within_seconds(10, || {
        read_ahead(
            SMALL,
            10_000,
            |_| 1,
            Ok,
            |i, _| match i {
                3 => bail!("no device memory"),
                _ => Ok(()),
            },
        )
        .unwrap_err()
        .to_string()
    });
    assert_eq!(err, "no device memory");
}

#[test]
fn a_panicking_reader_is_an_error_not_a_hang() {
    let err = within_seconds(10, || {
        read_ahead(
            SMALL,
            100,
            |_| 1,
            |i| match i {
                5 => panic!("reader bug"),
                _ => Ok(()),
            },
            |_, ()| Ok(()),
        )
        .unwrap_err()
        .to_string()
    });
    assert!(err.contains("panicked"), "{err}");
}
