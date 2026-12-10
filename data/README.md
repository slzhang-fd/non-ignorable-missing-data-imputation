# Data

## European Social Survey, round 9 (folder `ess/`)

The application uses the integrated file of round 9 of the European Social Survey (ESS), edition 3.2:

> European Social Survey European Research Infrastructure (ESS ERIC) (2023). ESS9 - integrated file, edition 3.2
> [Data set]. Sikt - Norwegian Agency for Shared Services in Education and Research.
> https://doi.org/10.21338/ess9e03_2

The ESS data are freely available for non-commercial use from the ESS Data Portal (https://ess.sikt.no) after a
free registration. To obtain the file used here, open "ESS9 - integrated file, edition 3.2" in the portal and
download it in CSV format (`ESS9e03_2.csv`, about 59 MB, 49,519 respondents in 29 countries). The questionnaire
and the codebook are available from the same page.

| File | Contents |
|---|---|
| `ess/response_xcov_data.csv` | The analysis file: 48,577 respondents, country code, 20 response variables, 10 covariates and one further indicator |
| `ess/post_weights.csv` | Country code and post-stratification weight (`pspwght`) of the same respondents, in the same order |
| `ess/prepare_ess9.py` | Builds the two files above from `ESS9e03_2.csv` |

The two CSV files are adapted from ESS round 9, edition 3.2. They are distributed under the licence of the ESS
data, CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). The authors of these materials are
not linked to or authorised by ESS ERIC.

To rebuild the files from the public file and compare them with the ones included:

```bash
python data/ess/prepare_ess9.py path/to/ESS9e03_2.csv rebuilt
```

The response file is reproduced byte for byte. The weights agree to 15 significant digits.

### Preparation steps

1. Refusal, "don't know" and "no answer" are set to missing in all variables.
2. For the two questions on the fairness of the respondent's own pay (`netifr`, `occinfr`), "not applicable"
   (respondents without income from work) is not treated as a missing value to be imputed. The response is set
   to the lowest category, and the indicator `netifrNA` is used as a covariate.
3. Variables are rescaled as described in the data dictionary below.
4. Respondents with a missing value in any covariate are removed (942 of 49,519).

### Data dictionary of `response_xcov_data.csv`

One row per respondent. Missing values are written as `NA` and occur only in the 20 response variables. The
column "Item" gives the question number of the response variables in the ESS round 9 source questionnaire.

| Column | Item | Description | Coding in the file | Type in the model |
|---|---|---|---|---|
| `cntry` | | Country | 0 to 28, the alphabetical order of the ISO codes: AT, BE, BG, CH, CY, CZ, DE, DK, EE, ES, FI, FR, GB, HR, HU, IE, IS, IT, LT, LV, ME, NL, NO, PL, PT, RS, SE, SI, SK | group |
| `hinctnta` | F41 | Household's total net income, decile in the country | 0, 0.1, ..., 0.9 (lowest to highest decile) | continuous |
| `ifredu` | G4 | Compared with others in the country, I had a fair chance of achieving the level of education I was seeking | 0, 0.1, ..., 1 (0 = does not apply at all, 1 = applies completely); "have not completed any education yet" is missing | continuous |
| `ifrjob` | G5 | ... I would have a fair chance of getting the job I was seeking | as `ifredu` | continuous |
| `evfredu` | G6 | Everyone in the country has a fair chance of achieving the level of education they seek | as `ifredu` | continuous |
| `evfrjob` | G7 | Everyone in the country has a fair chance of getting the jobs they seek | as `ifredu` | continuous |
| `netifr` | G14a | Own net pay is unfairly low, fair or unfairly high | 0, 0.1, ..., 0.8 (0 = extremely unfairly low, 0.4 = fair, 0.8 = extremely unfairly high); 0 if not applicable | continuous |
| `occinfr` | G17a | Pay of people in the same occupation as the respondent | as `netifr`; 0 if not applicable | continuous |
| `topinfr` | G18 | Income of the top 10% of full-time employees | as `netifr` | continuous |
| `btminfr` | G19 | Income of the bottom 10% of full-time employees | as `netifr` | continuous |
| `wltdffr` | G20 | Differences in wealth in the country (unfairly small, fair, unfairly large) | as `netifr` | continuous |
| `gvintcz` | G2 | The government takes into account the interests of all citizens | 0 = not at all, ..., 4 = a great deal | ordinal |
| `poltran` | G3 | Decisions in politics are transparent | 0 = not at all, ..., 4 = a great deal | ordinal |
| `sofrwrk` | G27 | A society is fair when hard-working people earn more than others | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `sofrpr` | G28 | A society is fair when it takes care of the poor and those in need | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `sofrprv` | G29 | A society is fair when people from families with high social status enjoy privileges | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `frprtpl` | G1 | The political system ensures that everyone has a fair chance to participate in politics | 0 = not at all, ..., 4 = a great deal | ordinal |
| `sofrdst` | G26 | A society is fair when income and wealth are equally distributed | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `ppldsrv` | G30 | By and large, people get what they deserve | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `jstprev` | G31 | Justice always prevails over injustice | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `pcmpinj` | G32 | People will be compensated for injustices | 0 = agree strongly, ..., 4 = disagree strongly | ordinal |
| `hhmmb` | | Number of people living regularly in the household | (number - 1) / 10 | covariate |
| `agea` | | Age in years | age / 100 | covariate |
| `eisced` | | Highest level of education, ES-ISCED (I to V2) | 0, 0.1, ..., 0.6 (lowest to highest level) | covariate |
| `health` | | Subjective general health | 0, 0.2, ..., 0.8 (0 = very good, 0.8 = very bad) | covariate |
| `mnactic` | | Main activity in the last 7 days | 1 = paid work, 0 = other | covariate |
| `bthcld` | | Ever given birth to or fathered a child | 0 = yes, 1 = no | covariate |
| `gndr` | | Gender | 0 = male, 1 = female | covariate |
| `everpartner` | | Ever lived with a spouse or partner, or ever married (from `evlvptn` and `evmar`) | 1 = yes, 0 = no | covariate |
| `brncntr` | | Born in the country | 0 = yes, 1 = no | covariate |
| `netifrNA` | | `netifr` not applicable | 1 = not applicable, 0 = otherwise | covariate |
| `occinfrNA` | | `occinfr` not applicable | 1 = not applicable, 0 = otherwise | not used as a covariate (it nearly coincides with `netifrNA`) |

`post_weights.csv` has two columns: `cntry` (as above) and `pspweights`, the post-stratification weight
`pspwght` of the ESS file.

## White wine quality data (folder `wine/`)

`wine/winequality-white.csv` is the white wine part of the Wine Quality data set (Cortez, Cerdeira, Almeida,
Matos and Reis, 2009), from the UCI Machine Learning Repository (https://doi.org/10.24432/C56S3T), licensed under
CC BY 4.0. It has 4,898 rows, 11 physicochemical measurements and a quality score, separated by semicolons, with
the variable names in the first row. It is used only by `code/simu_revision/notmiwae_study4/validate_wine.py`,
which checks our implementation of not-MIWAE against the results published by its authors.

## Simulated data

The simulation studies generate their own data. The seed of the true parameters is fixed and the seed of each
simulated data set is the replicate number, so the data of every replicate can be regenerated exactly.
