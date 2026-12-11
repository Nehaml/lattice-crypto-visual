# 🔐 Same Lattice, Two Keys: the trapdoor behind post-quantum crypto, visualised

![Same noisy messages decoded with the secret key (left) and the public key (right)](images/two_keys_side_by_side.png)

**▶ Try it live:** [side-by-side noise slider](https://nehaml.github.io/lattice-crypto-visual/noise_slider_two_keys.html) · [key-scramble animation](https://nehaml.github.io/lattice-crypto-visual/lattice_good_vs_bad_basis.html)

## The idea in 30 seconds

Lattice cryptography is the family behind the new post-quantum standards (such as ML-KEM, formerly Kyber). This project shows its core trick with the older and simpler **GGH** construction.

- A **lattice** is a regular grid of points in space.
- The same lattice can be described by many different **bases** (sets of arrows that generate it).
- The **secret key** is a short, nearly square basis. The **public key** is a long, skewed basis of the *same* lattice: `B_public = B_secret @ U`, where `U` is an integer matrix with determinant 1.
- A message is a lattice point plus small random **noise**. To decode, you find the nearest lattice point by writing the received point in a basis and rounding the coefficients (*Babai rounding*).
- With the secret basis, rounding lands on the right point. With the public basis, it often lands on the wrong one.

## What I measured

The same 60 noisy messages were decoded with both keys (3D lattice, cell size about 10):

| noise σ | secret key correct | public key correct |
|---|---|---|
| 0.5 | 100% | 100% |
| 1.0 | 100% | 95% |
| 1.5 | 100% | 70% |
| 2.0 | 95% | 58% |
| 2.5 | 87% | 50% |
| 3.0 | 68% | 33% |

The gap between the two columns is the trapdoor.

## The two demos

| File | What it shows |
|---|---|
| `noise_slider_two_keys.py` | Both keys side by side on the same noisy messages. Lines join each message to the lattice point that rounding picks (green = right, red = wrong). A slider changes the noise. |
| `lattice_good_vs_bad_basis.py` | The lattice points stay fixed while the basis is scrambled step by step from secret to public, using integer column operations, so every step is the same lattice. The decoding score updates live. |

![Key scramble: public basis](images/key_scramble.png)

## Run it

```bash
pip install -r requirements.txt
python noise_slider_two_keys.py
python lattice_good_vs_bad_basis.py
```

Each script opens the interactive figure and saves a self-contained HTML file in `docs/`. The HTML works offline and needs nothing installed. It also runs in Google Colab: paste a script into a cell and run it.

## Limits (honest notes)

- This is **3D**, so the public key is easy to break here: the LLL algorithm recovers a good basis in a fraction of a second. Real schemes use hundreds of dimensions, where no known algorithm (classical or quantum) does this efficiently.
- GGH itself has known weaknesses. Modern schemes such as ML-KEM use structured lattices and the Learning With Errors problem, but they rely on the same "good basis vs bad basis / noise" intuition.

## Next

- [ ] Implement LLL from scratch and show it recovering the secret basis in 3D (and failing as the dimension grows)

---
MIT License · Built by Neha Mishra
