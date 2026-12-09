# RoMeo 评测输入

本次实验从 PyTorch examples 保存的 Wikitext-2 test 文本取前 6144 个 token，切成三段。以下命令在仓库根目录执行。

```bash
curl -fL 'https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/test.txt' -o data/wikitext2-test.txt
printf '%s\n' 'd790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0  data/wikitext2-test.txt' | shasum -a 256 -c
```
