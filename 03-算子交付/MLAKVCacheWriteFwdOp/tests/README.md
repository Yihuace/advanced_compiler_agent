# tests

正确性用例取自 `TileOPs/tests/ops/test_mla_kv_cache_write_ascend.py`（9 例）与 `test_mla_kv_cache_write.py`（base 用例）。

```bash
python -m pytest tests/ops/test_mla_kv_cache_write_ascend.py -q --tileops-device npu   # 9 passed
python -m pytest tests/ops/test_mla_kv_cache_write.py -q --tileops-device npu          # 20 passed, 10 failed（既有 FP8 index_put 参考/inductor 环境限制）
```

v9 额外门禁：manifest 6/6 bit-exact、adv 38/38、fused 32/32、Slim 40/40、Grid 45/45、largeN 4/4、v7 adv 324/324、v8 adv 48/48、v9 Case3 4 pos × 3 slot × 3 scale = 36/36、stress 600/600、quant gate Case3+Case5 全 0 byte diff。benchmark 见 `benchmark/`。
