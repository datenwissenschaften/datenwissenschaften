# Dr. Franke Datenwissenschaften

![A small city run by agents at night: a studio, a gate with a green light, a workshop where two robots review code, an A/B lab, a library with a question-mark lantern, and a data lake, watched over by one human with a lantern](assets/banner.webp)

Data science and AI consulting: AI agents, data platforms on Spark, Airflow and Databricks, and MLOps, for engineering and data teams that want systems their own people can run. The best system is the smallest one that solves the problem.

Run by [Dr.-Ing. Martin Franke](https://www.datenwissenschaften.com/en/about?utm_source=github&utm_medium=profile&utm_campaign=portfolio&utm_content=profile-about), data scientist and AI engineer with 15+ years in machine learning, experimentation and large-scale data systems.

## AI agents running a product

[RetroSpeedLab](https://www.retrospeedlab.com) is the live proof: a game studio run by AI agents. Agents wrote its 24 original 8-bit games, an AI speedruns them live on Twitch, and automated developers fix, test and merge the code while a human decides from Discord. The whole product, from the console to the data platform, is one public monorepo: [retro-speedlab-suite](https://github.com/datenwissenschaften/retro-speedlab-suite).

Each repository below is a part of that studio, built so other teams can use it.

| Repository                                                                                | What it does                                                                                                                                                | Business value                                           | In RetroSpeedLab                                                              |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------- |
| [retro-speedlab-suite](https://github.com/datenwissenschaften/retro-speedlab-suite)       | Games, speedrun AI, website, stream, data platform and the automated developers                                                                             | A whole product run by agents, open to inspect           | The product                                                                   |
| [kanso](https://github.com/datenwissenschaften/kanso)                                     | Engineering standards for coding agents; kanso-runner works a plan one pull request per step                                                                | Agent changes that stay small, tested and reviewable     | Every agent works under it; its maintainer picks plan steps with kanso-runner |
| [mamori](https://github.com/datenwissenschaften/mamori)                                   | Hardening lessons for a small fleet of Dokku servers: fleet allowlists, Docker-aware firewalls, lockout-safe SSH, a second nameserver                       | Servers that block attackers but never each other        | Its three servers are hardened with it                                        |
| [repo-steward](https://github.com/datenwissenschaften/repo-steward)                       | The AI maintainer harness: its own console, Claude builds, merges gated by CI                                                                               | A repository that maintains itself while a human decides | Its maintainer runs on it                                                     |
| [experimentation-toolkit](https://github.com/datenwissenschaften/experimentation-toolkit) | Typed A/B test statistics: SRM checks, inference, multiple-testing correction, power, plus an MCP server and skills so agents plan, judge and explain tests | Decisions on evidence, not on a lucky p-value            | Judges lab changes, site experiments and the search bandit                    |
| [ops-gate](https://github.com/datenwissenschaften/ops-gate)                               | Root commands for agents: allowlisted verbs, rate limits, signed single-use approvals                                                                       | Agents repair production without a root shell            | The maintainer keeps the servers healthy through it                           |
| [agentic-data-analyst](https://github.com/datenwissenschaften/agentic-data-analyst)       | Questions in plain language: Claude writes read-only SQL, a second agent reviews it, DuckDB runs it                                                         | Self-service analytics without handing a model the data  | Powers "Ask me anything" over the speedrun data, on the web and in Discord    |
| [knotbase](https://github.com/datenwissenschaften/knotbase)                               | Self-hosted RAG chatbot for a website, grounded in its crawled pages                                                                                        | A website assistant on your own server                   | Next: the visitor chat on the site and the docs                               |
| [spark-data-quality](https://github.com/datenwissenschaften/spark-data-quality)           | Typed data-quality checks for PySpark DataFrames, one aggregation per suite                                                                                 | Bad rows stop at the gate, not in the dashboard          | Gates every write to the lakehouse's Delta tables                             |

These repositories hold no client code or data.

---

Projects, articles and talks: [datenwissenschaften.com](https://www.datenwissenschaften.com/?utm_source=github&utm_medium=profile&utm_campaign=portfolio&utm_content=profile-readme)
