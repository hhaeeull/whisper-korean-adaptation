CER (%) on the test set, by normalization step

| run            | raw   | punct   | numbers   | english   | nospace   |
|:---------------|:------|:--------|:----------|:----------|:----------|
| small_full     | 4.28  | 4.28    | 4.28      | 4.28      | 4.45      |
| small_lora     | 2.91  | 2.90    | 2.90      | 2.90      | 3.17      |
| small_zeroshot | 13.17 | 11.32   | 9.76      | 9.76      | 8.09      |
| turbo_zeroshot | 7.27  | 6.17    | 5.43      | 5.43      | 3.43      |

Training (time includes validation)

| run        | trainable params   | peak VRAM (GB)   | train time (h)   | GPU      | best step   | validation CER (%)   |
|:-----------|:-------------------|:-----------------|:-----------------|:---------|:------------|:---------------------|
| small_full | 241,734,912        | 5.04             | 3.1              | Tesla T4 | 3500        | 6.92                 |
| small_lora | 7,077,888          | 2.12             | 3.3              | Tesla T4 | 4000        | 7.76                 |
