# ShopSimulator

This is the embedded ShopSimulator environment used by the tutorial. The
snapshot includes the product archive, Environment v2.1, Reward v3 and the
structured `/api/shop_agent` service. Its upstream source commit is recorded in
[`EMBEDDED_SOURCE.json`](EMBEDDED_SOURCE.json).

The root UV project provides the simulator's Python 3.10 environment. Run these
commands from the repository root.

```bash
bash scripts/setup.sh
bash environments/ShopSimulator/shop_env/start.sh
```

Generated product JSON, search indexes, virtual environments and logs are not
committed.
