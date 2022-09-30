# Weather Big Data Contest 2022

[![Award](https://img.shields.io/badge/Award-Honorable%20Mention%20×%202-F2A900)](#award)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-00795A)](https://lightgbm.readthedocs.io)

Two prediction models built for the [2022 Weather Big Data Contest](https://modu.go.kr/front/epilogue/epilogueBbsViewPage.do?bbs_id=2b951b039b644bf680f3038c88ccbef8&searchkey=A&searchtxt=&miv_pageNo=21) of the **Korea Meteorological Administration (KMA)**. Our team *Suncream* received an Honorable Mention in both rounds.

| | Task 1: [UV index](uv_index) | Task 2: [Vascular disease](vascular_disease) |
|---|---|---|
| **Question** | How strong is the UV radiation at 15 stations? | How many vascular disease cases will a region have today? |
| **Input** | 16 satellite bands and hourly weather | Weather, forecasts and fine dust |
| **Period** | Spring and summer 2020–2021, tested on June 2022 | 2012–2015, tested on 2016 |
| **Final model** | LightGBM | Weighted mean of three boosting models |
| **Result** | RMSE **0.615** | Rank **12** (Aug 8, 2022) |
| **Report** | [PDF](uv_index/report/report.pdf) | [PDF](vascular_disease/report/report.pdf) |

![Test results of the models in both tasks](assets/results.png)

## Task 1: UV index from satellite data

```mermaid
flowchart LR
    A[Satellite data<br/>every 10 min] --> C[Fill gaps with<br/>cubic splines]
    B[Weather<br/>every hour] --> C
    C --> D["Drop variables<br/>with p > 0.05"]
    D --> E[LightGBM, XGBoost,<br/>random forest]
    E --> F[UV index<br/>June 2022]
```

| Model | RMSE, June–July 2021 (scaled) | RMSE, June 2022 |
|---|---|---|
| Random forest | 0.0325 | 2.180 |
| XGBoost | 0.0281 | 0.728 |
| **LightGBM** | **0.0260** | **0.615** |

The first column was measured on values scaled to 0–1, the second is the contest score in UV index units.

## Task 2: Vascular disease from the weather

```mermaid
flowchart LR
    A[Forecasts] --> D[Daily mean<br/>by region]
    B[Weather stations] --> D
    C[Fine dust] --> D
    D --> E[Join with daily<br/>hospital counts]
    E --> F[Gradient boosting]
    E --> G[XGBoost]
    E --> H[LightGBM]
    F & G & H --> I["Mean weighted<br/>by 1 / RMSE"]
```

| Model | RMSE, held-out months | Leaderboard rank, 2016 |
|---|---|---|
| Gradient boosting | 1.3834 | 18 |
| XGBoost | 1.3648 | 18 |
| LightGBM | 1.3659 | 13 |
| **Weighted ensemble** | – | **12** |

One month per season was held out: March 2012, June 2013, September 2014 and December 2015.

## Run it

The contest data may not be redistributed. The docstring of each `preprocess.py` lists the files it expects.

```bash
git clone https://github.com/kongshin/KMA-contest2022.git
cd KMA-contest2022
pip install -r requirements.txt

python -m uv_index.preprocess           # reads data/uv_index/raw
python -m uv_index.train

python -m vascular_disease.preprocess   # reads data/vascular_disease/raw
python -m vascular_disease.train
```

## Award

Honorable Mention (입선) in both rounds, confirmed by the KMA in September 2022.

<img src="assets/award_ko.png" alt="Letter of the Korea Meteorological Administration confirming both awards, in Korean" width="560">

---

*Original work: 2022. Repository cleaned up in January 2027.*
