CER (%) on the test set, by normalization step

| run               | raw   | punct   | numbers   | english   | nospace   |
|:------------------|:------|:--------|:----------|:----------|:----------|
| small_full        | 9.38  | 9.36    | 9.36      | 9.36      | 8.79      |
| small_lora        | 9.56  | 9.55    | 9.55      | 9.55      | 9.23      |
| small_lora_lr3e-4 | 7.56  | 7.55    | 7.55      | 7.55      | 7.09      |
| small_zeroshot    | 13.17 | 11.32   | 9.76      | 9.76      | 8.09      |
| turbo_zeroshot    | 7.27  | 6.17    | 5.43      | 5.43      | 3.43      |

Training (time includes validation)

| run               | trainable params   | peak VRAM (GB)   | train time (h)   | GPU      | best step   | validation CER (%)   |
|:------------------|:-------------------|:-----------------|:-----------------|:---------|:------------|:---------------------|
| small_full        | 241,734,912        | 5.04             | 2.8              | Tesla T4 | 4000        | 7.58                 |
| small_lora        | 7,077,888          | 2.12             | 3.4              | Tesla T4 | 500         | 9.67                 |
| small_lora_lr3e-4 | 7,077,888          | 2.12             | 3.2              | Tesla T4 | 4000        | 7.88                 |
