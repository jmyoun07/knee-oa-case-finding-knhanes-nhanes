# Data

No participant-level data are held in this repository. Both surveys are public and are
obtained from the source agencies under their own terms.

## KNHANES 2019-2021

Korea Disease Control and Prevention Agency, https://knhanes.kdca.go.kr

Download the combined-year SPSS files and place them in one directory:

    HN19_all.sav
    HN20_all.sav
    HN21_all.sav

The agency requires registration and agreement to its terms of use before download.

## NHANES August 2021 - August 2023

National Center for Health Statistics, https://wwwn.cdc.gov/nchs/nhanes

Download these XPT files into one directory:

    DEMO_L.xpt   demographics, survey weights, strata and primary sampling units
    BMX_L.xpt    body measures
    MCQ_L.xpt    medical conditions, including arthritis and its type
    PAQ_L.xpt    physical activity
    FNQ_L.xpt    functioning, including the walking and stair-climbing item
    HUQ_L.xpt    health status, including self-rated health

## A note on reading the XPT files

Zero is stored in these XPT files as a very small floating-point value rather than
exactly 0, so a plain equality test against 0 silently fails and turns valid answers into
missing values. `scripts/build.py` guards against this when deriving physical activity;
any reimplementation should do the same.
