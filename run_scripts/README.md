# Block-burst all-op runners

```bash
conda activate snnllm
cd run_scripts

bash run_block_burst.sh 0 Llama-3-8B 4 0.2
bash run_block_burst_sweep.sh 0 Llama-3-8B
```

| Env | Default |
|-----|---------|
| `PPL_DATASETS` | `wikitext2,c4,redpajama,pile` |
| `EVAL_TASKS` | `piqa,arc_easy,arc_challenge,winogrande` |
| `SKIP_EXISTING` | `1` |
| `TABLE_RATIOS` | `0.2 0.3` |
| `MAX_MEMORY` | `20GiB` (raise for 13B) |

Logs: `log/block_burst_all/{MODEL}/...`
