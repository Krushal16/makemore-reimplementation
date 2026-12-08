# Results summary

Written automatically by the notebooks. Lower loss is better.

| Model | Parameters | Train loss | Dev loss | Test loss |
|---|---|---|---|---|
| Bigram (counting) | 729 | 2.4548 | 2.4533 | 2.4584 |
| Bigram (neural net) | 729 | 2.4653 | 2.4634 | 2.4694 |
| MLP (Part 2) | 11,897 | 2.2295 | 2.2527 | 2.2526 |
| MLP + Kaiming + BatchNorm (Part 3) | 12,097 | 2.1302 | 2.1505 | 2.1492 |
| MLP + Kaiming, no BatchNorm (Part 3 ablation) | 11,897 | 2.0961 | 2.1351 | - |
| Bonus: BatchNorm MLP, context 3 | 12,097 | 2.1302 | 2.1505 | - |
| Bonus: BatchNorm MLP, context 5 | 16,097 | 2.0661 | 2.0994 | - |
| Bonus: BatchNorm MLP, context 8 | 22,097 | 2.0438 | 2.0911 | 2.0890 |

## Samples – Bigram (counting)

careah, ami, hlelikimri, reety, skandene, rahnen, deliyrc, kaqui, nelenia, chaiivin, le, g, d, br, jori

## Samples – Bigram (neural net)

careah, ami, hlelikimri, reety, salassae, rahnen, deliyrc, kaqui, nelenia, chaiivin, le, gph, bm, jori, qusan

## Samples – MLP (Part 2)

carlah, ambrilli, kimri, reviyah, cassne, mahuen, dellahtinaqhix, ramara, chaiir, kaleigh, ham, jorn, quint, sulin, alian, quistero, dearixi, fine, pirran, edaedo

## Samples – MLP + Kaiming + BatchNorm (Part 3)

carlah, amille, khi, mrix, taty, salaysie, mahnen, delynn, jarqui, nellara, chaiiv, kaleigh, ham, join, quinn, sulin, alianni, watelogiearyxi, jaxellinsley, dae

## Samples – Bonus: BatchNorm MLP, context 8

carmah, amille, khiimri, rehty, salaya, ejazhien, deniya, jareei, nellara, chaiir, kaleigh, hamondi, dessan, sulin, aliven, corter, giearyn, kakaen, dusan, edde
