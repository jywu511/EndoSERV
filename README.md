# EndoSERV

Absolute Monocular Endoscopic Localization via Real-to-Virtual Adaptation



```bash
python -m endoserv run --config recovery/route.json \
  --gallery case/gallery --real case/real --initial 50 \
  --out case/predictions.jsonl --save case/session.pt
python -m endoserv evaluate --predictions case/predictions.jsonl \
  --truth case/reference --mm-per-unit 1
python -m tools.frozen --config recovery/route.json --model case/session.pt \
  --real case/real --start 100 --out case/frozen.jsonl
```



