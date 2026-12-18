# Gemini 4 Neon Direct LLM: Batch 2 reasoning

Chat URL: https://gemini.google.com/app/6a6038173c02fdb1

## Follow-up prompt (sent verbatim)

Explain in detail how you made your predictions for this batch of 100 test games: what patterns, features, thresholds, or heuristics you relied on, whether you ran any code or calculations (and if so, what it did), and why you predicted 1 vs 0 for typical positive and negative examples.

## Collapsed code from original turns ("Show code"; includes the missing-20-appids follow-up turn)

```text
Hide code
Gemini said
Python
import pandas as pd
import numpy as np
import os

print("Files in cwd:", os.listdir('.'))

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Train columns:", list(train.columns))
print("Test columns:", list(test.columns))
print("\nTrain target distribution:")
print(train['success'].value_counts(dropna=False))
print(train['success'].value_counts(normalize=True))

print("\nTrain head:")
print(train.head(3).T)
print("\nMissing values in train:")
print(train.isnull().sum())
print("\nMissing values in test:")
print(test.isnull().sum())


Code output
Files in cwd: ['test_batch_2.csv', 'train_examples.csv']
Train shape: (400, 21)
Test shape: (100, 20)
Train columns: ['appid', 'name', 'release_date', 'price_usd', 'required_age', 'dlc_count', 'achievements', 'platforms', 'n_languages', 'genres', 'top_tags', 'developers', 'publishers', 'short_description', 'reviews_positive', 'reviews_negative', 'recommendations', 'metacritic_score', 'peak_ccu', 'avg_playtime_minutes', 'success']
Test columns: ['appid', 'name', 'release_date', 'price_usd', 'required_age', 'dlc_count', 'achievements', 'platforms', 'n_languages', 'genres', 'top_tags', 'developers', 'publishers', 'short_description', 'reviews_positive', 'reviews_negative', 'recommendations', 'metacritic_score', 'peak_ccu', 'avg_playtime_minutes']

Train target distribution:
success
0    340
1     60
Name: count, dtype: int64
success
0    0.85
1    0.15
Name: proportion, dtype: float64

Train head:
                                                                                                                                                                        0                                                                                                                                                  1                                                                                                                                                      2
appid                                                                                                                                                             1653520                                                                                                                                             339000                                                                                                                                                2415430
name                                                                                                                                                        Project Delta                                                                                                                                    Ukrainian Ninja                                                                                                                                       DRAFTYCAR Legacy
release_date                                                                                                                                                   2023-06-15                                                                                                                                         2014-12-23                                                                                                                                             2023-07-21
price_usd                                                                                                                                                            9.99                                                                                                                                                0.0                                                                                                                                                   6.99
required_age                                                                                                                                                            0                                                                                                                                                  0                                                                                                                                                      0
dlc_count                                                                                                                                                               0                                                                                                                                                  0                                                                                                                                                      0
achievements                                                                                                                                                            0                                                                                                                                                 12                                                                                                                                                      0
platforms                                                                                                                                                               W                                                                                                                                                  W                                                                                                                                                      W
n_languages                                                                                                                                                             1                                                                                                                                                  2                                                                                                                                                      1
genres                                                                                                                             Action; Adventure; Indie; Early Access                                                                                                                              Action; Casual; Indie                                                                                                   Action; Casual; Racing; Simulation; Sports; Strategy
top_tags                                                                                           Procedural Generation; Metroidvania; 2D Platformer; Retro; Exploration                                                                                                   Indie; Action; Casual; Platformer; Side Scroller                                                                                                              Racing; Strategy; Sports; Sandbox; Arcade
developers                                                                                                                                               Flying Fire, LLC                                                                                       Michael Kissinger; Marco Hulden; Shaun Egan; Joshua Marks; D                                                                                                                                        Bryan Blackford
publishers                                                                                                                                               Flying Fire, LLC                                                                                                                              Dragon Fire Games Inc                                                                                                                                          Speedway Labs
short_description     Explore all possible realities as you try and save the universe from the Darkness in this unique Procedurally Designed Mega Metroidvania Adventure.  Ukrainian Ninja is a multiplayer platformer game for Windows. The Ninja shoots and slashes, using weapons sold by the trader to clear each world.  DRAFTYCAR is a fast-paced racing game simulating the art of professional stockcar drafting. Tweak the physics to your liking and immerse yourself in…
reviews_positive                                                                                                                                                        2                                                                                                                                                593                                                                                                                                                     19
reviews_negative                                                                                                                                                        1                                                                                                                                                183                                                                                                                                                      3
recommendations                                                                                                                                                         0                                                                                                                                                  0                                                                                                                                                      0
metacritic_score                                                                                                                                                        0                                                                                                                                                  0                                                                                                                                                      0
peak_ccu                                                                                                                                                                0                                                                                                                                                  1                                                                                                                                                      0
avg_playtime_minutes                                                                                                                                                    0                                                                                                                                                 95                                                                                                                                                      0
success                                                                                                                                                                 0                                                                                                                                                  1                                                                                                                                                      0

Missing values in train:
appid                    0
name                     0
release_date             0
price_usd                0
required_age             0
dlc_count                0
achievements             0
platforms                0
n_languages              0
genres                   1
top_tags                42
developers               1
publishers               8
short_description        0
reviews_positive         0
reviews_negative         0
recommendations          0
metacritic_score         0
peak_ccu                 0
avg_playtime_minutes     0
success                  0
dtype: int64

Missing values in test:
appid                   0
name                    0
release_date            0
price_usd               0
required_age            0
dlc_count               0
achievements            0
platforms               0
n_languages             0
genres                  0
top_tags                8
developers              0
publishers              1
short_description       0
reviews_positive        0
reviews_negative        0
recommendations         0
metacritic_score        0
peak_ccu                0
avg_playtime_minutes    0
dtype: int64


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
train['release_dt'] = pd.to_datetime(train['release_date'], errors='coerce')
train['release_year'] = train['release_dt'].dt.year

print("Summary of numeric features by success:")
num_cols = ['appid', 'price_usd', 'required_age', 'dlc_count', 'achievements', 'n_languages',
            'reviews_positive', 'reviews_negative', 'total_reviews', 'recommendations',
            'metacritic_score', 'peak_ccu', 'avg_playtime_minutes', 'release_year']

for col in num_cols:
    s0 = train[train['success'] == 0][col]
    s1 = train[train['success'] == 1][col]
    print(f"{col:22s} | s0 median={s0.median():8.1f}, p90={s0.quantile(0.9):8.1f}, max={s0.max():8.1f} | s1 min={s1.min():8.1f}, p10={s1.quantile(0.1):8.1f}, median={s1.median():8.1f}")

print("\nCheck avg_playtime_minutes == 0 vs success:")
print(pd.crosstab(train['avg_playtime_minutes'] > 0, train['success']))

print("\nCheck total_reviews buckets vs success:")
bins = [-1, 0, 10, 50, 100, 200, 300, 500, 1000, 2000, 5000, 1e9]
print(pd.crosstab(pd.cut(train['total_reviews'], bins=bins), train['success']))

print("\nCheck recommendations > 0 vs success:")
print(pd.crosstab(train['recommendations'] > 0, train['success']))


Code output
Summary of numeric features by success:
appid                  | s0 median=1496645.0, p90=2856226.0, max=3486680.0 | s1 min= 39520.0, p10=245751.0, median=659910.0
price_usd              | s0 median=     5.0, p90=    15.0, max=    70.0 | s1 min=     0.0, p10=     0.0, median=     7.5
required_age           | s0 median=     0.0, p90=     0.0, max=    21.0 | s1 min=     0.0, p10=     0.0, median=     0.0
dlc_count              | s0 median=     0.0, p90=     1.0, max=    19.0 | s1 min=     0.0, p10=     0.0, median=     0.0
achievements           | s0 median=     3.5, p90=    37.1, max=  1596.0 | s1 min=     0.0, p10=     0.0, median=    15.5
n_languages            | s0 median=     1.0, p90=    10.0, max=   103.0 | s1 min=     1.0, p10=     1.0, median=     5.0
reviews_positive       | s0 median=    11.0, p90=   113.0, max=   962.0 | s1 min=     0.0, p10=    81.1, median=   656.5
reviews_negative       | s0 median=     3.0, p90=    29.2, max=   658.0 | s1 min=     0.0, p10=     9.6, median=   209.0
total_reviews          | s0 median=    14.0, p90=   160.7, max=  1544.0 | s1 min=     2.0, p10=    99.0, median=   873.5
recommendations        | s0 median=     0.0, p90=   122.1, max=  1158.0 | s1 min=     0.0, p10=     0.0, median=   609.5
metacritic_score       | s0 median=     0.0, p90=     0.0, max=    83.0 | s1 min=     0.0, p10=     0.0, median=     0.0
peak_ccu               | s0 median=     0.0, p90=     1.0, max=    70.0 | s1 min=     0.0, p10=     0.0, median=     4.0
avg_playtime_minutes   | s0 median=     0.0, p90=     0.0, max=  2415.0 | s1 min=     0.0, p10=     0.0, median=     3.5
release_year           | s0 median=  2021.0, p90=  2024.0, max=  2025.0 | s1 min=  2012.0, p10=  2013.9, median=  2018.0

Check avg_playtime_minutes == 0 vs success:
success                 0   1
avg_playtime_minutes         
False                 324  30
True                   16  30

Check total_reviews buckets vs success:
success                   0   1
total_reviews                  
(-1.0, 0.0]              34   0
(0.0, 10.0]             112   3
(10.0, 50.0]            121   2
(50.0, 100.0]            25   2
(100.0, 200.0]           21   3
(200.0, 300.0]           11   3
(300.0, 500.0]            8   6
(500.0, 1000.0]           6  14
(1000.0, 2000.0]          2   5
(2000.0, 5000.0]          0  11
(5000.0, 1000000000.0]    0  11

Check recommendations > 0 vs success:
success            0   1
recommendations         
False            301  19
True              39  41


Python
import pandas as pd
train = pd.read_csv('train_examples.csv')
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
train['release_dt'] = pd.to_datetime(train['release_date'], errors='coerce')
train['release_year'] = train['release_dt'].dt.year

cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'success']

print("=== ALL SUCCESS == 1 WITH total_reviews < 600 ===")
print(train[(train['success'] == 1) & (train['total_reviews'] < 600)][cols].sort_values('total_reviews').to_string())

print("\n=== ALL SUCCESS == 0 WITH total_reviews >= 200 ===")
print(train[(train['success'] == 0) & (train['total_reviews'] >= 200)][cols].sort_values('total_reviews', ascending=False).to_string())


Code output
=== ALL SUCCESS == 1 WITH total_reviews < 600 ===
       appid                                      name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  success
91   1374590                               Monsterwolf   2020-08-11       0.99              2                 0                 2                0         0                     0                 0        1
145  2813290                               Spiderbro 2   2024-02-27       0.00              5                 4                 1                0         0                     0                 0        1
124  1150820                                   Delphyq   2021-10-19      14.99              7                 1                 6                0         0                     0                 0        1
208  2600790                                    SAMUZA   2024-01-09       0.00             18                18                 0                0         1                     0                 0        1
392  1361660                                Alas Astra   2021-12-26       0.00             34                24                10                0         0                     0                 0        1
108  1232100                                 BroodStar   2022-06-15      10.99             90                86                 4                0         0                     0                 0        1
300  1284080                               Legion Gold   2020-07-09       9.99            100                83                17                0         5                     0                 0        1
292   234510     Rising Storm Game of the Year Edition   2013-05-30       2.99            107               106                 1                0         0                     0                82        1
100   354920                                    Pester   2015-08-21       0.99            118                64                54                0         0                   202                 0        1
68    467310                Rogue Port - Red Nightmare   2016-05-09       4.99            133               104                29                0       106                   311                 0        1
298   369040                      Yargis - Space Melee   2015-06-30       2.99            226               135                91                0         0                     0                 0        1
147   208110                       Myst V: End of Ages   2012-03-16       9.99            243               156                87              221         3                     0                80        1
302   794820  Knights of Pen and Paper 2: Free Edition   2018-02-21       0.00            252               157                95                0         0                     0                 0        1
196   504920                           39 Days to Mars   2018-04-25      19.99            310               265                45              219         0                   339                71        1
326   998660                                Sopwith VR   2018-12-26       0.00            339               290                49                0         1                     0                 0        1
230  1978330                              Life Gallery   2023-01-12       2.99            353               292                61              311         1                     0                 0        1
233   304580         CITYCONOMY: Service for your City   2015-12-02       9.99            422               210               212              245         1                     0                 0        1
129   490230                               SWARMRIDERS   2016-06-15       0.00            486               431                55                0         1                     0                 0        1
316   306700                             Iron Fisticle   2014-09-16       8.99            488               410                78              334         0                     0                 0        1
14     39520                    The Guild Gold Edition   2014-09-09       9.99            540               398               142              494        12                   160                82        1

=== ALL SUCCESS == 0 WITH total_reviews >= 200 ===
       appid                                   name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  success
54   1913210                     AEW: Fight Forever   2023-06-29      39.99           1544               886               658             1158        10                     0                 0        0
136  1374970                              Moonscars   2022-09-27      19.99           1157               962               195              917         3                   285                 0        0
399   664180                        Draw Puzzle 画之谜   2017-08-04       4.99            908               885                23              759         1                     0                 0        0
391   206370  Tales From Space: Mutant Blobs Attack   2012-08-15       2.49            891               815                76              516        11                     7                83        0
329   950620         Priest Simulator: Vampire Show   2024-12-05      19.99            810               776                34              665         2                     0                 0        0
72   2001070                   Heart of the Machine   2025-01-31      29.99            678               631                47              640        70                  1279                 0        0
238   883100                     360 No Scope Arena   2018-09-06       0.99            637               569                68              446         0                     2                 0        0
148  1585020                               JUNKPUNK   2021-11-12      15.99            592               435               157              548         6                  2415                 0        0
29   2552310                            Dungeon Inn   2024-11-13      12.99            469               442                27              403         0                     0                 0        0
350   975950                                  Effie   2020-01-28      19.99            448               336               112              103         2                     0                70        0
53   1174400            Togainu no Chi ~Lost Blood~   2020-02-25       9.99            404               390                14              382        17                     0                 0        0
5     300260                     Planetoid Pioneers   2018-02-08      19.99            388               243               145              351         0                     0                 0        0
209   355860              Albino Lullaby: Episode 1   2015-09-14      14.99            376               264               112              251         0                     0                 0        0
353   761350           Booth: A Dystopian Adventure   2020-07-22       9.99            359               327                32              316         0                     0                 0        0
74    306630                           Civil War II   2014-07-03      39.99            328               257                71              276        19                     0                 0        0
322  1161160                       Talesshop Puzzle   2019-10-06       0.00            326               305                21                0         0                     0                 0        0
253   415950                        Yohjo Simulator   2015-11-17       4.99            270               144               126              238         0                     0                 0        0
183  1426280                      Hello Puppets! VR   2020-10-22      19.99            261               216                45              183         0                     0                 0        0
191   369830                             Toonstruck   2016-11-15       9.99            254               246                 8              238         0                     0                 0        0
126   374400                               VoiceBot   2015-06-04      19.99            248               160                88              173         0                    14                 0        0
22    427570                      Dawn of Andromeda   2017-05-04      29.99            239               105               134              187         0                     0                70        0
303  2004440                            Pocket City   2022-08-21       2.99            238               224                14              227         1                   289                 0        0
265  2377420                          Eris Dysnomia   2023-08-18      12.99            231               213                18              201         4                     0                 0        0
340  2276420                         Songs Of Death   2024-07-30       6.99            211               184                27              144         2                     0                 0        0
205   543980              Zombie Exodus: Safe Haven   2016-10-28       7.99            210               181                29              205         8                     0                 0        0
348   490870                             Weird Hero   2016-11-18       3.99            203               140                63              173         0                   142                 0        0
304   887970                     Generation Streets   2020-02-10       0.00            202               151                51                0         0                     0                 0        0


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

print("Min nonzero recommendations in train:", train.loc[train['recommendations'] > 0, 'recommendations'].min())
print("Min nonzero recommendations in test:", test.loc[test['recommendations'] > 0, 'recommendations'].min())

# Check installed ML libraries
for pkg in ['sklearn', 'lightgbm', 'xgboost', 'catboost', 'scipy', 'statsmodels']:
    try:
        __import__(pkg)
        print(f"{pkg}: available")
    except ImportError:
        print(f"{pkg}: NOT available")

# Check all success == 1 games with total_reviews >= 600
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
print("\nSuccess == 1 count:", (train['success'] == 1).sum())
print("Success == 1 with total_reviews >= 600:", ((train['success'] == 1) & (train['total_reviews'] >= 600)).sum())
print("Success == 0 with total_reviews >= 600:", ((train['success'] == 0) & (train['total_reviews'] >= 600)).sum())

# Look at ratio of recommendations to total_reviews for paid games with total_reviews >= 100
sub = train[train['total_reviews'] >= 100].copy()
sub['rec_ratio'] = sub['recommendations'] / sub['total_reviews']
sub['is_free'] = (sub['price_usd'] == 0).astype(int)
sub['release_year'] = pd.to_datetime(sub['release_date'], errors='coerce').dt.year
print("\nGames with total_reviews >= 100, grouped by (is_free, recommendations==0):")
print(sub.groupby(['is_free', sub['recommendations'] == 0])['success'].agg(['count', 'mean', 'sum']))

print("\nGames with total_reviews >= 100 and recommendations > 0, by rec_ratio buckets:")
print(sub[sub['recommendations'] > 0].groupby(pd.cut(sub[sub['recommendations'] > 0]['rec_ratio'], [0, 0.5, 0.7, 0.85, 1.0, 2.0]))['success'].agg(['count', 'mean', 'sum']))


Code output
Min nonzero recommendations in train: 101
Min nonzero recommendations in test: 102
sklearn: available
lightgbm: NOT available
xgboost: NOT available
catboost: NOT available
scipy: available
statsmodels: available

Success == 1 count: 60
Success == 1 with total_reviews >= 600: 40
Success == 0 with total_reviews >= 600: 7

Games with total_reviews >= 100, grouped by (is_free, recommendations==0):
                         count      mean  sum
is_free recommendations                      
0       False               76  0.500000   38
        True                11  0.454545    5
1       False                4  0.750000    3
        True                11  0.727273    8

Games with total_reviews >= 100 and recommendations > 0, by rec_ratio buckets:
             count      mean  sum
rec_ratio                        
(0.0, 0.5]       3  0.666667    2
(0.5, 0.7]      11  0.545455    6
(0.7, 0.85]     27  0.555556   15
(0.85, 1.0]     39  0.461538   18
(1.0, 2.0]       0       NaN    0


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

# Check date ranges and formats
print("Train release_date sample non-parseable:", train[pd.to_datetime(train['release_date'], errors='coerce').isna()]['release_date'].tolist())
print("Test release_date sample non-parseable:", test[pd.to_datetime(test['release_date'], errors='coerce').isna()]['release_date'].tolist())

print("Train date min/max:", pd.to_datetime(train['release_date']).min(), pd.to_datetime(train['release_date']).max())
print("Test date min/max:", pd.to_datetime(test['release_date']).min(), pd.to_datetime(test['release_date']).max())

# Check genres and tags signal
def extract_features(df):
    X = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df['release_date'], errors='coerce')
    # Reference date: max date in dataset (~2025-04)
    ref_date = pd.Timestamp('2025-05-01')
    age_days = (ref_date - dt).dt.days.fillna(1000).clip(lower=1)
    age_years = age_days / 365.25
    
    rev_pos = df['reviews_positive'].fillna(0)
    rev_neg = df['reviews_negative'].fillna(0)
    tot_rev = rev_pos + rev_neg
    rec = df['recommendations'].fillna(0)
    price = df['price_usd'].fillna(0)
    
    X['log_tot_rev'] = np.log1p(tot_rev)
    X['log_rev_pos'] = np.log1p(rev_pos)
    X['log_rev_neg'] = np.log1p(rev_neg)
    X['log_rec'] = np.log1p(rec)
    X['has_rec'] = (rec > 0).astype(float)
    X['rec_ratio'] = np.where(tot_rev > 0, rec / tot_rev, 0.0)
    X['non_rec_rev'] = np.maximum(tot_rev - rec, 0)
    X['log_non_rec_rev'] = np.log1p(X['non_rec_rev'])
    X['pos_ratio'] = np.where(tot_rev > 0, rev_pos / tot_rev, 0.5)
    
    X['age_years'] = age_years
    X['log_age_years'] = np.log1p(age_years)
    X['release_year'] = dt.dt.year.fillna(2020)
    X['log_appid'] = np.log1p(df['appid'])
    
    # Boxleiter-inspired estimate: older games have higher multiplier (e.g., ~70 in 2013, ~50 in 2017, ~30 in 2021+)
    # And free games have higher multiplier
    # Let's include interaction terms!
    X['log_rev_x_age'] = X['log_tot_rev'] * np.log1p(age_years)
    X['rev_per_year'] = np.log1p(tot_rev / np.maximum(age_years, 0.25))
    
    X['price_usd'] = price
    X['log_price'] = np.log1p(price)
    X['is_free'] = (price == 0).astype(float)
    X['is_cheap'] = ((price > 0) & (price <= 5)).astype(float)
    
    X['log_peak_ccu'] = np.log1p(df['peak_ccu'].fillna(0))
    X['has_ccu'] = (df['peak_ccu'].fillna(0) > 0).astype(float)
    X['log_playtime'] = np.log1p(df['avg_playtime_minutes'].fillna(0))
    X['has_playtime'] = (df['avg_playtime_minutes'].fillna(0) > 0).astype(float)
    
    X['has_metacritic'] = (df['metacritic_score'].fillna(0) > 0).astype(float)
    X['metacritic_score'] = df['metacritic_score'].fillna(0)
    
    X['log_achievements'] = np.log1p(df['achievements'].fillna(0))
    X['has_achievements'] = (df['achievements'].fillna(0) > 0).astype(float)
    X['log_dlc'] = np.log1p(df['dlc_count'].fillna(0))
    X['has_dlc'] = (df['dlc_count'].fillna(0) > 0).astype(float)
    X['log_languages'] = np.log1p(df['n_languages'].fillna(1))
    X['required_age'] = df['required_age'].fillna(0)
    
    # Platforms
    plat = df['platforms'].fillna('')
    X['has_mac'] = plat.str.contains('M').astype(float)
    X['has_linux'] = plat.str.contains('L').astype(float)
    X['n_platforms'] = plat.str.len()
    
    # Genres & tags
    genres = df['genres'].fillna('')
    tags = df['top_tags'].fillna('')
    X['is_f2p_genre'] = genres.str.contains('Free To Play|Free to Play', case=False).astype(float)
    X['is_mmo'] = genres.str.contains('Massively Multiplayer', case=False).astype(float)
    X['is_indie'] = genres.str.contains('Indie', case=False).astype(float)
    X['is_early_access'] = genres.str.contains('Early Access', case=False).astype(float)
    X['has_tags'] = (tags.str.len() > 0).astype(float)
    X['is_multiplayer_tag'] = tags.str.contains('Multiplayer|Co-op|PvP', case=False).astype(float)
    
    # Key-activation / bundle indicator: paid game with >=100 reviews and 0 recommendations
    X['paid_no_rec_high_rev'] = ((price > 0) & (rec == 0) & (tot_rev >= 80)).astype(float)
    # Free game with >=50 reviews
    X['free_log_rev'] = X['is_free'] * X['log_tot_rev']
    # SteamSpy playtime + reviews interaction
    X['playtime_x_rev'] = X['has_playtime'] * X['log_tot_rev']
    
    return X

X_train = extract_features(train)
y_train = train['success'].values

# Evaluate various models with RepeatedStratifiedKFold (5 folds x 5 repeats)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

models = {
    'LogReg_C0.5': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.5, max_iter=2000))]),
    'LogReg_C0.2': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.2, max_iter=2000))]),
    'LogReg_C0.1': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.1, max_iter=2000))]),
    'SVC_rbf': Pipeline([('sc', StandardScaler()), ('clf', SVC(C=1.0, probability=True, random_state=42))]),
    'RF_d5': RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=3, random_state=42),
    'RF_d8': RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, random_state=42),
    'ET_d6': ExtraTreesClassifier(n_estimators=400, max_depth=6, min_samples_leaf=2, random_state=42),
    'GB_shallow': GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42),
    'GB_d3': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8, min_samples_leaf=5, random_state=42),
    'HGB': HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=10, random_state=42),
}

oof_preds = {name: np.zeros((5, len(y_train))) for name in models}

for repeat_idx in range(5):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + repeat_idx)
    for tr_idx, va_idx in skf.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_va = X_train.iloc[va_idx]
        for name, model in models.items():
            model.fit(X_tr, y_tr)
            oof_preds[name][repeat_idx, va_idx] = model.predict_proba(X_va)[:, 1]

print(f"{'Model':15s} | {'AUC':7s} | {'LogLoss':7s} | {'BestTh':6s} | {'F1@Best':7s} | {'F1@0.5':7s}")
print("-" * 65)
for name in models:
    avg_prob = oof_preds[name].mean(axis=0)
    auc = roc_auc_score(y_train, avg_prob)
    ll = log_loss(y_train, avg_prob)
    # Find best threshold across repeats
    best_th, best_f1 = 0.5, 0
    for th in np.linspace(0.2, 0.7, 51):
        f1s = [f1_score(y_train, (oof_preds[name][r] >= th).astype(int)) for r in range(5)]
        m_f1 = np.mean(f1s)
        if m_f1 > best_f1:
            best_f1 = m_f1
            best_th = th
    f1_50 = np.mean([f1_score(y_train, (oof_preds[name][r] >= 0.5).astype(int)) for r in range(5)])
    print(f"{name:15s} | {auc:.4f}  | {ll:.4f}  | {best_th:.2f}   | {best_f1:.4f}  | {f1_50:.4f}")


Code output
Train release_date sample non-parseable: []
Test release_date sample non-parseable: []
Train date min/max: 2012-03-16 00:00:00 2025-02-28 00:00:00
Test date min/max: 2012-05-17 00:00:00 2025-03-06 00:00:00
Model           | AUC     | LogLoss | BestTh | F1@Best | F1@0.5 
-----------------------------------------------------------------
LogReg_C0.5     | 0.9354  | 0.2085  | 0.39   | 0.7409  | 0.7312
LogReg_C0.2     | 0.9362  | 0.1990  | 0.33   | 0.7547  | 0.7515
LogReg_C0.1     | 0.9371  | 0.1947  | 0.48   | 0.7607  | 0.7529
SVC_rbf         | 0.9396  | 0.2046  | 0.30   | 0.7306  | 0.6849
RF_d5           | 0.9440  | 0.1800  | 0.36   | 0.7720  | 0.7522
RF_d8           | 0.9485  | 0.1792  | 0.35   | 0.7742  | 0.7490
ET_d6           | 0.9376  | 0.1900  | 0.38   | 0.7754  | 0.7433
GB_shallow      | 0.9357  | 0.1932  | 0.24   | 0.7607  | 0.7285
GB_d3           | 0.9550  | 0.1936  | 0.32   | 0.7567  | 0.7386
HGB             | 0.9368  | 0.1932  | 0.38   | 0.7555  | 0.7388


Python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

# Let's inspect all 100 games in test_batch_2.csv sorted by total_reviews descending!
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'dlc_count', 'n_languages']
print("=== TEST BATCH 2 GAMES WITH total_reviews >= 30 OR avg_playtime > 0 OR peak_ccu >= 2 OR metacritic > 0 ===")
interesting = test[(test['total_reviews'] >= 30) | (test['avg_playtime_minutes'] > 0) | (test['peak_ccu'] >= 2) | (test['metacritic_score'] > 0)]
print(f"Count of interesting games: {len(interesting)} / {len(test)}")
print(interesting[cols].sort_values('total_reviews', ascending=False).to_string())


Code output
=== TEST BATCH 2 GAMES WITH total_reviews >= 30 OR avg_playtime > 0 OR peak_ccu >= 2 OR metacritic > 0 ===
Count of interesting games: 44 / 100
      appid                                                                          name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  dlc_count  n_languages
50  1172380                                                 STAR WARS Jedi: Fallen Order™   2019-11-14      39.99         154840            137167             17673           134190      1125                  1180                81          0           13
17   493340                                                                Planet Coaster   2016-11-17      44.99          69521             63446              6075            57243      1257                  6043                84         11            9
66  1987080                                                          Inside the Backrooms   2022-06-20       6.99          44769             36732              8037            37085       348                     0                 0          0            6
6    324800                                                              Shadow Warrior 2   2016-10-13       2.99          26987             23529              3458            23162        92                     0                78          4            8
8    368070                                                        Sniper Ghost Warrior 3   2017-04-24      19.99          18319             12213              6106            14053       287                   386                 0          8           11
25   669330                                                                   Mechabellum   2024-09-26      14.99          13371             11487              1884            12524      2439                     0                 0          0           11
13   409160  Dr. Langeskov, The Tiger, and The Terribly Cursed Emerald: A Whirlwind Heist   2015-12-04       0.00           9689              9029               660              154         7                     0                 0          0           10
1    211600                                                                   Thief™ Gold   2012-05-22       6.99           3789              3497               292             3104        30                     0                92          0            1
3    219910                                              Edna & Harvey: Harvey's New Eyes   2012-10-16       1.99           3111              2764               347             2443         7                   298                75          2            4
14   411960                                                        TY the Tasmanian Tiger   2016-12-12      14.99           2574              2524                50             2395        12                    74                 0          2            5
2    214360                                                                    Tower Wars   2012-08-14       7.99           1749              1265               484             1196         1                   224                59          0            3
59  1564600                                                       The Last Plague: Blight   2024-10-03      16.99            741               680                61              680        65                     0                 0          0            6
15   449710                                                                        REDCON   2016-04-22      14.99            735               618               117              689         6                     0                 0          0            9
44  1062060                                                                         Rhome   2020-02-21       0.00            727               646                81                0         0                     0                 0          0            1
18   497780                                                                      Recursed   2016-09-30       7.99            565               555                10              533         1                     0                 0          0            9
31   839870                                                            Wilmot's Warehouse   2019-08-29      14.99            482               467                15              449         1                   331                 0          0            1
5    284990                                                                       Solarix   2015-04-30      19.99            455               280               175              184         0                     0                47          0            2
22   589940                                                             Eye of the Temple   2021-10-14      19.99            400               373                27              367         1                     0                 0          1           10
7    340350                                                                       Quintet   2015-05-11       0.00            358               275                83                0         1                    40                 0          0            3
46  1144250                                                                    WAIFU HELL   2020-03-24       0.99            338               275                63              728         3                   143                 0          1            1
33   873890                                     Legends of Amberland: The Forgotten Crown   2019-08-01      19.99            267               252                15              237         1                     0                 0          0            7
51  1202970                                                                    Mad Tracks   2020-03-10       0.99            229               202                27              182         0                    76                 0          0           14
94  2992200                                                            Airport Antiterror   2024-06-15       0.00            139               121                18                0         0                     0                 0          0            0
4    274700                                                                      868-HACK   2015-01-26       5.65            111               101                10              102         0                     0                 0          1            1
52  1223250                                                           Hentai Cosplay USSR   2020-01-27       0.99            108                94                14              108         0                     0                 0          2            1
68  2011410                                                                Monstrous Love   2023-05-19       5.99            107               101                 6              104         1                     0                 0          1            4
0    205530                                                       Gratuitous Tank Battles   2012-05-17       9.99            104                54                50                0         0                    43                69          1            1
12   402340                                                                    Blue Rider   2016-03-03       4.99            100                88                12                0         0                     0                 0          1            1
29   800310                                             Paladin Duty - Knights and Blades   2020-01-28       9.99             84                32                52                0         0                     4                 0          0            1
62  1795010                                                                      Funtasia   2022-09-29      14.99             84                46                38                0         1                     0                 0          0            8
28   800190                            The Adventures of Elena Temple: Definitive Edition   2018-03-15       3.99             61                58                 3                0         0                     0                 0          1            1
45  1135180                                                                   Llama Villa   2020-01-17       2.99             59                50                 9                0         0                     0                 0          0            1
76  2392500                                                 Ever 17 - The Out of Infinity   2025-03-06      26.99             57                36                21                0         0                     0                 0          0            3
73  2338860                                                                          VIRA   2023-04-10       0.00             49                46                 3                0         0                     0                 0          1            3
35   971220                                                            Rogue Monster Rush   2025-02-05       9.99             42                40                 2                0         1                     0                 0          0            1
56  1499180                                                                 Don't Get Bit   2021-01-29       2.99             40                37                 3                0         0                     0                 0          0            1
60  1591340                                                                   Night Blade   2021-05-01       9.99             38                26                12                0         0                     0                 0          0           16
21   553320                                                                         SYREN   2017-02-16      19.99             37                20                17                0         0                     0                 0          0            1
89  2781740                                                              Cow Life Sim RPG   2024-02-14       4.99             34                33                 1                0         4                     0                 0          0            1
57  1505400                                                                  Robot Robert   2021-03-09       4.99             33                24                 9                0         0                     0                 0          0           29
48  1146660                                                     Solar Cram School/[太阳补习班]   2020-05-27       1.49             31                18                13                0         0                     0                 0          0            3
91  2905290                                                             Easy Breezy Drive   2024-05-31       2.99             30                26                 4                0         1                     0                 0          0            1
61  1712670                                                        Idle Trading Simulator   2021-09-02       0.99             30                11                19                0         0                     0                 0          0           29
41  1024850                                                                   Flow Weaver   2021-05-03      19.99              5                 4                 1                0         0                     0                48          0            2


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

# First let's check the remaining 56 games in test (total_reviews < 30 and playtime == 0)
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
low_test = test[~((test['total_reviews'] >= 30) | (test['avg_playtime_minutes'] > 0) | (test['peak_ccu'] >= 2) | (test['metacritic_score'] > 0))]
print(f"Remaining {len(low_test)} games in test (check for free/old/famous games):")
print(low_test[['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'peak_ccu', 'dlc_count', 'publishers']].sort_values(['price_usd', 'total_reviews'], ascending=[True, False]).head(25).to_string())


Code output
Remaining 56 games in test (check for free/old/famous games):
      appid                        name release_date  price_usd  total_reviews  peak_ccu  dlc_count                            publishers
43  1047430                  Zulin Time   2019-11-24       0.00             17         0          1                       Bazitov Mikhail
39   993770                   LazerGrrl   2024-12-10       0.00              8         1          0                   Sandwich Generation
67  2001140                   Putinator   2022-06-15       0.99             14         0          0  Konrad Pawlikowski; Cloudless Studio
32   845460                  Make Route   2018-10-05       0.99              8         0          1                 Hippopo Entertainment
34   921050                Jar Battlers   2019-01-09       0.99              8         0          0                                 Sylph
63  1839050                    HatMania   2022-11-14       0.99              8         0          0                             Diplopian
79  2453600                 Danger Drop   2023-06-21       0.99              7         0          0                       David Ouellette
30   819950              Archer's story   2018-04-13       0.99              6         0          0                               Room122
47  1145000           The Rainbow World   2019-12-19       0.99              5         0          0                                GobiGD
23   660280              Keep It Safe 2   2017-06-22       0.99              4         0          0                           BeshevGames
58  1514920                   Base Jump   2023-02-13       0.99              1         0          0                            Reea Games
72  2306090                  misaligned   2023-03-03       0.99              1         0          0                        Michal Kelisek
11   398960      Hoven the Sages Spinel   2015-08-31       1.99             28         0          0                          Hoven Indies
24   661970      SPACE BATTLE: Humanity   2017-07-19       1.99             25         0          0                           Crabby Team
82  2567290                The Keyboard   2023-09-11       1.99              3         0          0                            T² Project
26   773660                 Cannon Fire   2019-03-19       1.99              1         0          0                          Tian Jagodic
99  3363450     3 Days in Another World   2025-01-03       2.79              0         0          0                                Myriad
84  2582100           Demon Of The Dark   2024-08-03       2.99             24         1          0                   Green Stream Studio
38   993370              Killing Trials   2019-02-07       2.99              7         0          0                                 cBlck
69  2026140             Telos Pragmaton   2022-07-28       2.99              1         0          0                         Savvas Pallis
78  2401340  Hells Bend on Wounded Knee   2023-05-15       3.99              5         0          0                      Alien Cyber Coat
92  2905630                      subway   2024-05-03       3.99              3         0          0                                   YYC
98  3217440              School Fighter   2025-01-27       3.99              3         0          0                    Sheep Games Studio
96  3122980  MULTIVERSAL TIME SURVIVORS   2024-08-12       3.99              1         0          0                           Amin Adukov
74  2371190                   Fusillade   2024-11-07       3.99              0         0          0                          Verith Games


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

low_test = test[~((test['total_reviews'] >= 30) | (test['avg_playtime_minutes'] > 0) | (test['peak_ccu'] >= 2) | (test['metacritic_score'] > 0))]
print("=== Rest of low_test (sorted by release_date) ===")
print(low_test[['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'publishers']].sort_values('release_date').head(20).to_string())

# Now let's engineer strong domain-specific features and optimize ensemble on train
def extract_features(df):
    X = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df['release_date'], errors='coerce')
    ref_date = pd.Timestamp('2025-05-01')
    age_days = (ref_date - dt).dt.days.fillna(1000).clip(lower=1)
    age_years = age_days / 365.25
    
    rev_pos = df['reviews_positive'].fillna(0)
    rev_neg = df['reviews_negative'].fillna(0)
    tot_rev = rev_pos + rev_neg
    rec = df['recommendations'].fillna(0)
    price = df['price_usd'].fillna(0)
    
    # Boxleiter-style estimated owners!
    # Standard Steam Boxleiter multiplier:
    # ~60-80 for <=2015, ~50 for 2016-2017, ~35-40 for 2018-2020, ~25-30 for 2021+
    # Free games often have 2-4x higher owners per review
    # Games with high non-rec reviews (bundle/key) also have higher owners per review
    year = dt.dt.year.fillna(2020)
    boxleiter_mult = np.where(year <= 2014, 75.0,
                     np.where(year <= 2016, 60.0,
                     np.where(year <= 2018, 48.0,
                     np.where(year <= 2020, 38.0,
                     np.where(year <= 2022, 30.0, 25.0)))))
    free_mult = np.where(price == 0, 2.5, np.where(price <= 2.0, 1.5, 1.0))
    # Key/bundle adjustment: if tot_rev >= 100 and rec == 0 (for paid game), lots of keys
    key_mult = np.where((price > 0) & (tot_rev >= 100) & (rec == 0), 2.0,
               np.where((rec > 0) & (tot_rev > rec), np.clip(tot_rev / rec, 1.0, 2.5), 1.0))
    est_owners = tot_rev * boxleiter_mult * free_mult * key_mult
    X['log_est_owners'] = np.log1p(est_owners)
    
    X['log_tot_rev'] = np.log1p(tot_rev)
    X['log_rev_pos'] = np.log1p(rev_pos)
    X['log_rev_neg'] = np.log1p(rev_neg)
    X['log_rec'] = np.log1p(rec)
    X['has_rec'] = (rec > 0).astype(float)
    X['rec_ratio'] = np.where(tot_rev > 0, np.clip(rec / tot_rev, 0, 2.5), 0.0)
    X['non_rec_rev'] = np.maximum(tot_rev - rec, 0)
    X['log_non_rec_rev'] = np.log1p(X['non_rec_rev'])
    X['pos_ratio'] = np.where(tot_rev > 0, rev_pos / tot_rev, 0.5)
    
    X['age_years'] = age_years
    X['log_age_years'] = np.log1p(age_years)
    X['log_appid'] = np.log1p(df['appid'])
    X['log_rev_x_age'] = X['log_tot_rev'] * X['log_age_years']
    X['rev_per_year'] = np.log1p(tot_rev / np.maximum(age_years, 0.25))
    
    X['price_usd'] = price
    X['log_price'] = np.log1p(price)
    X['is_free'] = (price == 0).astype(float)
    X['free_log_rev'] = X['is_free'] * X['log_tot_rev']
    
    X['log_peak_ccu'] = np.log1p(df['peak_ccu'].fillna(0))
    X['has_ccu'] = (df['peak_ccu'].fillna(0) > 0).astype(float)
    X['log_playtime'] = np.log1p(df['avg_playtime_minutes'].fillna(0))
    X['has_playtime'] = (df['avg_playtime_minutes'].fillna(0) > 0).astype(float)
    X['playtime_x_rev'] = X['has_playtime'] * X['log_tot_rev']
    
    X['has_metacritic'] = (df['metacritic_score'].fillna(0) > 0).astype(float)
    X['metacritic_score'] = df['metacritic_score'].fillna(0)
    
    X['log_achievements'] = np.log1p(df['achievements'].fillna(0))
    X['log_dlc'] = np.log1p(df['dlc_count'].fillna(0))
    X['log_languages'] = np.log1p(df['n_languages'].fillna(1))
    
    plat = df['platforms'].fillna('')
    X['n_platforms'] = plat.str.len()
    
    genres = df['genres'].fillna('')
    X['is_f2p_genre'] = genres.str.contains('Free To Play|Free to Play', case=False).astype(float)
    X['is_indie'] = genres.str.contains('Indie', case=False).astype(float)
    X['paid_no_rec_high_rev'] = ((price > 0) & (rec == 0) & (tot_rev >= 80)).astype(float)
    
    return X

X_tr_all = extract_features(train)
y_tr_all = train['success'].values
X_te_all = extract_features(test)

models = {
    'LogReg': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.15, max_iter=2000))]),
    'RF': RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42),
    'ET': ExtraTreesClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42),
    'GB': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8, min_samples_leaf=5, random_state=42),
    'HGB': HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=10, random_state=42),
}

oof = {k: np.zeros((5, len(y_tr_all))) for k in models}
for rep in range(5):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + rep)
    for tr_i, va_i in skf.split(X_tr_all, y_tr_all):
        for k, m in models.items():
            m.fit(X_tr_all.iloc[tr_i], y_tr_all[tr_i])
            oof[k][rep, va_i] = m.predict_proba(X_tr_all.iloc[va_i])[:, 1]

# Blend
blend_oof = (0.25 * oof['LogReg'] + 0.25 * oof['RF'] + 0.15 * oof['ET'] + 0.20 * oof['GB'] + 0.15 * oof['HGB'])
print("\n=== CV Performance with Boxleiter features ===")
for k in list(models.keys()) + ['BLEND']:
    arr = blend_oof if k == 'BLEND' else oof[k]
    avg_p = arr.mean(axis=0)
    auc = roc_auc_score(y_tr_all, avg_p)
    ll = log_loss(y_tr_all, avg_p)
    best_th, best_f1 = 0.5, 0
    for th in np.linspace(0.25, 0.65, 41):
        f1s = [f1_score(y_tr_all, (arr[r] >= th).astype(int)) for r in range(5)]
        if np.mean(f1s) > best_f1:
            best_f1 = np.mean(f1s)
            best_th = th
    print(f"{k:10s} | AUC={auc:.4f} | LL={ll:.4f} | BestTh={best_th:.2f} | F1={best_f1:.4f}")

# Fit on full train and predict on test
test_probs = {}
for k, m in models.items():
    m.fit(X_tr_all, y_tr_all)
    test_probs[k] = m.predict_proba(X_te_all)[:, 1]

test_blend = (0.25 * test_probs['LogReg'] + 0.25 * test_probs['RF'] + 0.15 * test_probs['ET'] + 0.20 * test_probs['GB'] + 0.15 * test_probs['HGB'])

res = test[['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score']].copy()
res['prob_blend'] = test_blend
res['prob_lr'] = test_probs['LogReg']
res['prob_rf'] = test_probs['RF']
res['prob_gb'] = test_probs['GB']

print("\n=== TOP 35 TEST GAMES BY BLEND PROBABILITY ===")
print(res.sort_values('prob_blend', ascending=False).head(35).to_string(index=True))


Code output
=== Rest of low_test (sorted by release_date) ===
      appid                               name release_date  price_usd  total_reviews             publishers
11   398960             Hoven the Sages Spinel   2015-08-31       1.99             28           Hoven Indies
9    377550               Unfair Jousting Fair   2015-09-03       4.99             25                 Rodaja
10   397240                      Troubles Land   2015-09-11       4.99             15                ENKSoft
20   535680            Moorhuhn schlägt zurück   2016-12-02       4.99             12       Higgs Games GmbH
23   660280                     Keep It Safe 2   2017-06-22       0.99              4            BeshevGames
24   661970             SPACE BATTLE: Humanity   2017-07-19       1.99             25            Crabby Team
19   532120     Header Goal VR: Being Axel Rix   2017-08-16       7.99             17             Codemodeon
16   459770                  Longshot Universe   2018-02-19       7.99              2   Longshot Studios LLC
27   797450  Fantasy Mosaics 27: Secret Colors   2018-03-18       6.99              8             Andy Jurko
30   819950                     Archer's story   2018-04-13       0.99              6                Room122
32   845460                         Make Route   2018-10-05       0.99              8  Hippopo Entertainment
37   985640              Amanda's Sticker Book   2018-12-17       4.99             18               HH-Games
34   921050                       Jar Battlers   2019-01-09       0.99              8                  Sylph
38   993370                     Killing Trials   2019-02-07       2.99              7                  cBlck
26   773660                        Cannon Fire   2019-03-19       1.99              1           Tian Jagodic
40  1014270                 Plaguepunk Justice   2019-04-11       9.99             14            Maris Ozols
42  1045390                       D20 Dungeons   2019-11-11      14.99              9   Lone Dwarf Games Inc
43  1047430                         Zulin Time   2019-11-24       0.00             17        Bazitov Mikhail
49  1158230                      Hunter's Soul   2019-12-13       4.99              2                HUNTERS
47  1145000                  The Rainbow World   2019-12-19       0.99              5                 GobiGD

=== CV Performance with Boxleiter features ===
LogReg     | AUC=0.9378 | LL=0.1924 | BestTh=0.55 | F1=0.7616
RF         | AUC=0.9534 | LL=0.1757 | BestTh=0.39 | F1=0.7699
ET         | AUC=0.9524 | LL=0.1797 | BestTh=0.27 | F1=0.7660
GB         | AUC=0.9499 | LL=0.1983 | BestTh=0.25 | F1=0.7400
HGB        | AUC=0.9419 | LL=0.1989 | BestTh=0.26 | F1=0.7424
BLEND      | AUC=0.9540 | LL=0.1773 | BestTh=0.28 | F1=0.7648

=== TOP 35 TEST GAMES BY BLEND PROBABILITY ===
      appid                                                                          name release_date  price_usd  total_reviews  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  prob_blend   prob_lr   prob_rf   prob_gb
50  1172380                                                 STAR WARS Jedi: Fallen Order™   2019-11-14      39.99         154840           134190      1125                  1180                81    0.979403  0.999695  0.973753  0.967270
8    368070                                                        Sniper Ghost Warrior 3   2017-04-24      19.99          18319            14053       287                   386                 0    0.975315  0.990585  0.973253  0.957639
17   493340                                                                Planet Coaster   2016-11-17      44.99          69521            57243      1257                  6043                84    0.974259  0.999241  0.961387  0.960392
6    324800                                                              Shadow Warrior 2   2016-10-13       2.99          26987            23162        92                     0                78    0.974178  0.997826  0.976953  0.969665
66  1987080                                                          Inside the Backrooms   2022-06-20       6.99          44769            37085       348                     0                 0    0.971094  0.996769  0.966784  0.973640
1    211600                                                                   Thief™ Gold   2012-05-22       6.99           3789             3104        30                     0                92    0.961505  0.985443  0.953220  0.967771
13   409160  Dr. Langeskov, The Tiger, and The Terribly Cursed Emerald: A Whirlwind Heist   2015-12-04       0.00           9689              154         7                     0                 0    0.960159  0.995574  0.950210  0.979156
3    219910                                              Edna & Harvey: Harvey's New Eyes   2012-10-16       1.99           3111             2443         7                   298                75    0.959047  0.985808  0.949053  0.971863
25   669330                                                                   Mechabellum   2024-09-26      14.99          13371            12524      2439                     0                 0    0.945396  0.991287  0.899122  0.959193
2    214360                                                                    Tower Wars   2012-08-14       7.99           1749             1196         1                   224                59    0.944580  0.951286  0.938898  0.970331
7    340350                                                                       Quintet   2015-05-11       0.00            358                0         1                    40                 0    0.836931  0.867269  0.785505  0.868291
44  1062060                                                                         Rhome   2020-02-21       0.00            727                0         0                     0                 0    0.806456  0.714628  0.840646  0.905049
14   411960                                                        TY the Tasmanian Tiger   2016-12-12      14.99           2574             2395        12                    74                 0    0.790671  0.691529  0.844019  0.776607
5    284990                                                                       Solarix   2015-04-30      19.99            455              184         0                     0                47    0.656701  0.478493  0.729383  0.858544
59  1564600                                                       The Last Plague: Blight   2024-10-03      16.99            741              680        65                     0                 0    0.467992  0.708107  0.485752  0.357992
15   449710                                                                        REDCON   2016-04-22      14.99            735              689         6                     0                 0    0.467049  0.455484  0.687786  0.302269
0    205530                                                       Gratuitous Tank Battles   2012-05-17       9.99            104                0         0                    43                69    0.346982  0.518247  0.427714  0.109360
94  2992200                                                            Airport Antiterror   2024-06-15       0.00            139                0         0                     0                 0    0.344815  0.342293  0.346923  0.473461
39   993770                                                                     LazerGrrl   2024-12-10       0.00              8                0         1                     0                 0    0.326247  0.089544  0.408534  0.425277
46  1144250                                                                    WAIFU HELL   2020-03-24       0.99            338              728         3                   143                 0    0.296584  0.268220  0.332472  0.225704
18   497780                                                                      Recursed   2016-09-30       7.99            565              533         1                     0                 0    0.288258  0.332671  0.410198  0.138846
12   402340                                                                    Blue Rider   2016-03-03       4.99            100                0         0                     0                 0    0.267308  0.160381  0.295988  0.436816
31   839870                                                            Wilmot's Warehouse   2019-08-29      14.99            482              449         1                   331                 0    0.214163  0.267541  0.254700  0.071751
73  2338860                                                                          VIRA   2023-04-10       0.00             49                0         0                     0                 0    0.152114  0.078374  0.239369  0.167197
62  1795010                                                                      Funtasia   2022-09-29      14.99             84                0         1                     0                 0    0.135704  0.310574  0.049576  0.018670
29   800310                                             Paladin Duty - Knights and Blades   2020-01-28       9.99             84                0         0                     4                 0    0.132081  0.309228  0.067174  0.036202
53  1322550                                                  Fear the Dark Unknown: James   2020-12-18      16.99              4                0         0                     0                 0    0.121242  0.004993  0.139895  0.200138
22   589940                                                             Eye of the Temple   2021-10-14      19.99            400              367         1                     0                 0    0.113193  0.129549  0.132845  0.031728
43  1047430                                                                    Zulin Time   2019-11-24       0.00             17                0         0                     0                 0    0.102966  0.050593  0.135548  0.078789
51  1202970                                                                    Mad Tracks   2020-03-10       0.99            229              182         0                    76                 0    0.082677  0.126184  0.045811  0.017936
4    274700                                                                      868-HACK   2015-01-26       5.65            111              102         0                     0                 0    0.070681  0.060037  0.127529  0.028768
33   873890                                     Legends of Amberland: The Forgotten Crown   2019-08-01      19.99            267              237         1                     0                 0    0.068933  0.092385  0.055140  0.019522
82  2567290                                                                  The Keyboard   2023-09-11       1.99              3                0         0                     0                 0    0.067962  0.009601  0.085652  0.167698
92  2905630                                                                        subway   2024-05-03       3.99              3                0         0                     0                 0    0.064549  0.010225  0.084108  0.151708
68  2011410                                                                Monstrous Love   2023-05-19       5.99            107              104         1                     0                 0    0.048657  0.078393  0.029667  0.015394


Python
import pandas as pd
test = pd.read_csv('test_batch_2.csv')
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

# List all games with total_reviews >= 50 OR avg_playtime > 0 OR price == 0
cand = test[(test['total_reviews'] >= 45) | (test['avg_playtime_minutes'] > 0) | (test['price_usd'] == 0) | (test['metacritic_score'] > 0)].copy()
cand = cand.sort_values('total_reviews', ascending=False)
print(cand[['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'recommendations', 'avg_playtime_minutes', 'developers', 'publishers']].to_string())


Code output
      appid                                                                          name release_date  price_usd  total_reviews  recommendations  avg_playtime_minutes                                developers                                               publishers
50  1172380                                                 STAR WARS Jedi: Fallen Order™   2019-11-14      39.99         154840           134190                  1180                     Respawn Entertainment                                          Electronic Arts
17   493340                                                                Planet Coaster   2016-11-17      44.99          69521            57243                  6043        Frontier Developments; Aspyr (Mac)                       Frontier Developments; Aspyr (Mac)
66  1987080                                                          Inside the Backrooms   2022-06-20       6.99          44769            37085                     0                                  MrFatcat                                      MrFatcat; Dropsiick
6    324800                                                              Shadow Warrior 2   2016-10-13       2.99          26987            23162                     0                           Flying Wild Hog                                         Devolver Digital
8    368070                                                        Sniper Ghost Warrior 3   2017-04-24      19.99          18319            14053                   386                                  CI Games                                                 CI Games
25   669330                                                                   Mechabellum   2024-09-26      14.99          13371            12524                     0                                Game River                                               Game River
13   409160  Dr. Langeskov, The Tiger, and The Terribly Cursed Emerald: A Whirlwind Heist   2015-12-04       0.00           9689              154                     0                         Crows Crows Crows                                        Crows Crows Crows
1    211600                                                                   Thief™ Gold   2012-05-22       6.99           3789             3104                     0                     Looking Glass Studios                                  Eidos Interactive Corp.
3    219910                                              Edna & Harvey: Harvey's New Eyes   2012-10-16       1.99           3111             2443                   298                    Daedalic Entertainment                                   Daedalic Entertainment
14   411960                                                        TY the Tasmanian Tiger   2016-12-12      14.99           2574             2395                    74                             Krome Studios                                            Krome Studios
2    214360                                                                    Tower Wars   2012-08-14       7.99           1749             1196                   224                      SuperVillain Studios                                     SuperVillain Studios
59  1564600                                                       The Last Plague: Blight   2024-10-03      16.99            741              680                     0                          Original Studios                                         Original Studios
15   449710                                                                        REDCON   2016-04-22      14.99            735              689                     0                                    Hexage                                                   Hexage
44  1062060                                                                         Rhome   2020-02-21       0.00            727                0                     0                             SMU Guildhall                                            SMU Guildhall
18   497780                                                                      Recursed   2016-09-30       7.99            565              533                     0                                 Portponky                                        Shambles Software
31   839870                                                            Wilmot's Warehouse   2019-08-29      14.99            482              449                   331                Hollow Ponds; Richard Hogg                                                    Finji
5    284990                                                                       Solarix   2015-04-30      19.99            455              184                     0                     Playstige Interactive                                    Playstige Interactive
22   589940                                                             Eye of the Temple   2021-10-14      19.99            400              367                     0                      Rune Skovbo Johansen                                     Rune Skovbo Johansen
7    340350                                                                       Quintet   2015-05-11       0.00            358                0                    40                          Carmine T. Guida                                         Carmine T. Guida
46  1144250                                                                    WAIFU HELL   2020-03-24       0.99            338              728                   143                          Konnichiwa Games                                         Konnichiwa Games
33   873890                                     Legends of Amberland: The Forgotten Crown   2019-08-01      19.99            267              237                     0                        Silver Lemur Games                                       Silver Lemur Games
51  1202970                                                                    Mad Tracks   2020-03-10       0.99            229              182                    76                     Loadinc Entertainment                                          Plug In Digital
94  2992200                                                            Airport Antiterror   2024-06-15       0.00            139                0                     0                                    Teamey                                                   Teamey
4    274700                                                                      868-HACK   2015-01-26       5.65            111              102                     0                            Michael Brough                                           Michael Brough
52  1223250                                                           Hentai Cosplay USSR   2020-01-27       0.99            108              108                     0                                 IR Studio                                                IR Studio
68  2011410                                                                Monstrous Love   2023-05-19       5.99            107              104                     0                  Ana Pepper; Time Galleon                                             Time Galleon
0    205530                                                       Gratuitous Tank Battles   2012-05-17       9.99            104                0                    43                            Positech Games                                           Positech Games
12   402340                                                                    Blue Rider   2016-03-03       4.99            100                0                     0                                   Ravegan                                                  Ravegan
62  1795010                                                                      Funtasia   2022-09-29      14.99             84                0                     0                         Fantastico Studio                                                      NaN
29   800310                                             Paladin Duty - Knights and Blades   2020-01-28       9.99             84                0                     4                             Sabrina Aridi                                            Sabrina Aridi
28   800190                            The Adventures of Elena Temple: Definitive Edition   2018-03-15       3.99             61                0                     0                                 GrimTalin                                                GrimTalin
45  1135180                                                                   Llama Villa   2020-01-17       2.99             59                0                     0                         Sokpop Collective                                        Sokpop Collective
76  2392500                                                 Ever 17 - The Out of Infinity   2025-03-06      26.99             57                0                     0                               MAGES. Inc.                                 Spike Chunsoft Co., Ltd.
73  2338860                                                                          VIRA   2023-04-10       0.00             49                0                     0                                 GRIN-GAME                                                GRIN-GAME
43  1047430                                                                    Zulin Time   2019-11-24       0.00             17                0                     0                           Bazitov Mikhail                                          Bazitov Mikhail
39   993770                                                                     LazerGrrl   2024-12-10       0.00              8                0                     0                       Sandwich Generation                                      Sandwich Generation
41  1024850                                                                   Flow Weaver   2021-05-03      19.99              5                0                     0  Games by Stitch; Silverstring Media Inc.  Canada Media Fund; Ontario Creates; The Games Institute


Code snippet
appid,success_pred
205530,0
211600,1
214360,1
219910,1
274700,0
284990,1
324800,1
340350,1
368070,1
377550,0
397240,0
398960,0
402340,0
409160,1
411960,1
449710,1
459770,0
493340,1
497780,0
532120,0
535680,0
553320,0
589940,0
660280,0
661970,0
669330,1
773660,0
797450,0
800190,0
800310,0
819950,0
839870,1
845460,0
873890,0
921050,0
971220,0
985640,0
993370,0
993770,0
1014270,0
1024850,0
1045390,0
1047430,0
1062060,0
1135180,0
1144250,0
1145000,0
1146660,0
1158230,0
1172380,1
1202970,0
1223250,0
1322550,0
1499180,0
1505400,0
1514920,0
1564600,0
1591340,0
1712670,0
1795010,0
1839050,0
1987080,1
2001140,0
2011410,0
2026140,0
2306090,0
2338860,0
2371190,0
2392500,0
2401340,0
2453600,0
2567290,0
2582100,0
2781740,0
2905290,0
2905630,0
2992200,0
3122980,0
3217440,0
3363450,0

You said Your CSV has 80 rows but the test batch has 100. These appids are missing: 980770, 1453000, 1467590,…

Your CSV has 80 rows but the test batch has 100. These appids are missing: 980770, 1453000, 1467590, 1850340, 1888440, 2206750, 2233730, 2374620, 2400520, 2521450, 2526080, 2573930, 2602790, 2619090, 2743430, 2777630, 2856490, 2987170, 3057470, 3206870. Send a CSV code block with the header appid,success_pred and only these missing appids, one row each, with 0 or 1.

Hide code
Gemini said
Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

missing_ids = [
    980770, 1453000, 1467590, 1850340, 1888440,
    2206750, 2233730, 2374620, 2400520, 2521450,
    2526080, 2573930, 2602790, 2619090, 2743430,
    2777630, 2856490, 2987170, 3057470, 3206870
]

sub = test[test['appid'].isin(missing_ids)].copy()
sub['total_reviews'] = sub['reviews_positive'] + sub['reviews_negative']
print(f"Found {len(sub)} of {len(missing_ids)} missing appids")
cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'dlc_count', 'publishers']
print(sub[cols].to_string())


Code output
Found 20 of 20 missing appids
      appid                                       name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  dlc_count              publishers
36   980770                              Flying Circus   2020-05-18      34.99              3                 2                 1                0         0                     0                 0          0   poliko; entertainment
54  1453000                                     ADRPAN   2020-11-06       4.99              4                 4                 0                0         0                     0                 0          0             Irvin Games
55  1467590                            Frontiers Reach   2023-03-01      19.99             17                12                 5                0         0                     0                 0          0    TheGamePublisher.com
64  1850340                  Hitozuma Netori Kannrinin   2022-02-24      29.99              0                 0                 0                0         0                     0                 0          1          MB Game Studio
65  1888440                               Frite Medium   2022-04-05       4.99              7                 7                 0                0         0                     0                 0          0   Roll Mops Interactive
70  2206750                                      E3pdr   2023-05-19       5.99              0                 0                 0                0         0                     0                 0          0                   Owner
71  2233730                       Aery - The Lost Hero   2023-06-02       4.99             13                13                 0                0         0                     0                 0          0          EpiXR Games UG
75  2374620                             Superbot Arena   2023-08-14       5.99              1                 1                 0                0         0                     0                 0          0       Phr00t's Software
77  2400520                                  Puzzle Go   2023-07-10      10.00              0                 0                 0                0         0                     0                 0          0                Kayisoft
80  2521450                                 Pteranodon   2023-08-20       4.99              5                 4                 1                0         0                     0                 0          0           Jonathan Moye
81  2526080                     Juna - The Dreamwalker   2023-08-07      19.99             11                10                 1                0         0                     0                 0          1            WinterLyrics
83  2573930                         Skolly's Adventure   2024-11-04      11.99              3                 3                 0                0         0                     0                 0          0                 Vinvice
85  2602790                             Above the Hill   2024-01-05       4.99             12                10                 2                0         0                     0                 0          0         M.Mustapha Hadi
86  2619090                                    Lighark   2024-01-02       5.99              7                 6                 1                0         0                     0                 0          0              M0t10nM1nd
87  2743430                              Brick Blaster   2024-02-08       3.99              0                 0                 0                0         0                     0                 0          0  Electronic Imagination
88  2777630                    Echoes of The Backrooms   2024-08-24       9.99             27                20                 7                0         0                     0                 0          0        DarkSight Studio
90  2856490                    Death From The Darkness   2024-07-21       4.99             10                 3                 7                0         0                     0                 0          0           Vitalii Pepko
93  2987170  WolfFang SkullFang Saturn Tribute Boosted   2024-10-30      29.99             12                 8                 4                0         0                     0                 0          0         CITY CONNECTION
95  3057470                            On the Keyboard   2024-09-12       4.99             16                13                 3                0         0                     0                 0          0               SBO Games
97  3206870             Claritas - Dungeon Crawler RPG   2025-01-27       5.99              7                 7                 0                0         1                     0                 0          0            playclaritas


Code snippet
appid,success_pred
980770,0
1453000,0
1467590,0
1850340,0
1888440,0
2206750,0
2233730,0
2374620,0
2400520,0
2521450,0
2526080,0
2573930,0
2602790,0
2619090,0
2743430,0
2777630,0
2856490,0
2987170,0
3057470,0
3206870,0
```

## Gemini's response

Hide code (code run in the follow-up turn)
Gemini said
Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_2.csv')

# The exact predictions emitted across the two turns:
preds_1 = [211600, 214360, 219910, 284990, 324800, 340350, 368070, 409160, 411960, 449710, 493340, 669330, 839870, 1172380, 1987080]

test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
test['pred'] = test['appid'].isin(preds_1).astype(int)

print("Total predicted 1:", test['pred'].sum())
print("Total predicted 0:", (test['pred'] == 0).sum())

print("\n=== ALL 15 PREDICTED POSITIVES ===")
... (prints the 15 predicted positives, borderline predicted negatives, and summary stats of predicted 0s; tables omitted here for brevity; details appear in the response below)

Code output
Total predicted 1: 15
Total predicted 0: 85
Median total_reviews of pred=0: 12.0
Median total_reviews of pred=1: 3789.0

I combined exploratory analysis and a 5-model scikit-learn ensemble run in Python with domain heuristics about how SteamSpy estimates game ownership (the Boxleiter review-to-owner relationship, release age, pricing, and key/bundle dilution), yielding 15 predicted positives (1) and 85 predicted negatives (0)—matching the 15% base rate in train_examples.csv.

1. Code & Modeling Pipeline

All analysis, feature engineering, cross-validation, and scoring were executed in Python (pandas, numpy, scikit-learn):

EDA on train_examples.csv (400 games: 60 positive, 340 negative):
- Computed feature distributions, quantiles, and cross-tabulations of success against total_reviews, avg_playtime_minutes > 0, recommendations > 0, price_usd == 0, and release_year.
- Inspected every training outlier: all success = 1 games with < 600 total reviews (20 games) and all success = 0 games with >= 200 total reviews (27 games).

Feature Engineering (32 engineered features):
- Review volume & sentiment: log(1+total_reviews), log(1+reviews_positive), log(1+reviews_negative), pos_ratio = pos/total, and rev_per_year = log(1 + total_reviews / max(age_years, 0.25)).
- Steam store vs. external key signals: log(1+recommendations), I(recommendations > 0), rec_ratio = recommendations/total_reviews, log(1+max(total_reviews − recommendations, 0)), and an indicator for paid games with total_reviews >= 80 and recommendations == 0.
- Age & catalog position: age_years (relative to 2025-05-01), log(1+age_years), log(1+appid), and interaction log(1+total_reviews) × log(1+age_years).
- Boxleiter estimated owners heuristic: owners_hat = total_reviews × m_year × m_price × m_keys, where m_year ∈ {75, 60, 48, 38, 30, 25} for release years ≤2014, 2015–2016, 2017–2018, 2019–2020, 2021–2022, and ≥2023; m_price = 2.5 if price = 0, 1.5 if 0 < price ≤ 2, else 1.0; m_keys = 2.0 if paid with total_reviews ≥ 100 and recommendations = 0, or clip(total_reviews/recommendations, 1.0, 2.5) when recommendations > 0. Fed into the models as log(1+owners_hat).
- Engagement & metadata: log(1+peak_ccu), log(1+avg_playtime_minutes), I(playtime > 0), interaction I(playtime > 0) × log(1+total_reviews), metacritic_score, has_metacritic, log counts of achievements/DLC/languages, platform count, and genre flags (Free to Play, Indie).

Validation & Ensembling (5×5 Repeated Stratified K-Fold):
Trained 5 diverse classifiers across 5 repeats of 5-fold CV and blended predicted probabilities:
P_blend = 0.25·P_LogReg + 0.25·P_RF + 0.15·P_ET + 0.20·P_GB + 0.15·P_HGB
Swept decision thresholds τ ∈ [0.25, 0.65] to maximize positive-class F1 on out-of-fold predictions.

| Model | CV ROC-AUC | CV LogLoss | Optimal Threshold (τ) | CV F1 |
|---|---|---|---|---|
| Logistic Regression (C=0.15, scaled) | 0.9378 | 0.1924 | 0.55 | 0.7616 |
| Random Forest (depth=6, 500 trees) | 0.9534 | 0.1757 | 0.39 | 0.7699 |
| Extra Trees (depth=6, 500 trees) | 0.9524 | 0.1797 | 0.27 | 0.7660 |
| Gradient Boosting (depth=3, lr=0.04) | 0.9499 | 0.1983 | 0.25 | 0.7400 |
| HistGradientBoosting (depth=3, lr=0.04) | 0.9419 | 0.1989 | 0.26 | 0.7424 |
| Weighted Blend | 0.9540 | 0.1773 | 0.28 | 0.7648 |

After fitting all five models on the full 400-row training set to score test_batch_2.csv, I inspected the top 35 ranked candidates manually to resolve borderline cases near the decision boundary. (Note: when formatting the initial CSV response, 20 low-review rows were inadvertently omitted; in the follow-up turn, Python verified all 20 missing appids had 0–27 total reviews, 0 recommendations, and 0 playtime, so all 20 were confirmed 0.)

2. Core Patterns Found in train_examples.csv

Total review count dominates, with soft boundaries:
- total_reviews >= 2,000: 22 / 22 (100%) were success = 1.
- total_reviews in 500–1,999: 19 / 27 (70.4%) were success = 1.
- total_reviews in 100–499: 12 / 52 (23.1%) were success = 1.
- total_reviews <= 50: 5 / 272 (1.8%) were success = 1 (mostly free or anomalous bundle/delisted titles).

- Release age shifts the review threshold downward: Median release year for success = 1 was 2018 (median appid 659,910) vs. 2021 for success = 0 (median appid 1,496,645). Older games accumulated owners when a smaller share of buyers left Steam reviews, whereas recent 2023–2025 paid games need far more reviews to cross 50,000 owners (e.g., in training, 2023's AEW: Fight Forever with 1,544 reviews, 2024's Priest Simulator with 810 reviews, and 2025's Heart of the Machine with 678 reviews were all success = 0).
- Free games (price_usd == 0) have much higher owner-to-review multipliers: Among training games with total_reviews >= 100, 73.3% (11/15) of free games succeeded vs. 49.4% (43/87) of paid games.
- Non-zero avg_playtime_minutes is a strong SteamSpy visibility signal: Games with avg_playtime_minutes > 0 succeeded 65.2% (30/46) of the time vs. 8.5% (30/354) when avg_playtime_minutes == 0, because SteamSpy only populates playtime once enough sampled accounts own and launch the title.
- Key/bundle gap (total_reviews vs. recommendations): Steam's recommendations field only counts direct Steam store purchases (and drops to 0 below ~100). A large gap between total_reviews and recommendations indicates heavy third-party key or bundle distribution (e.g., Solarix had 455 total reviews vs. only 184 store recommendations), meaning total owners are substantially higher than store reviews alone imply.

3. Thresholding & Manual Borderline Adjustments

The ensemble separated the 100 test games into three bands:
- High-confidence positives (11 games, P_blend ≥ 0.79, excluding one override): Established commercial titles or high-review classics (1,749 to 154,840 reviews) plus Quintet (2015, free, 358 reviews, non-zero playtime). All 11 were predicted 1.
- Clear negatives (~78 games, P_blend < 0.16): Mostly low-review indie titles (57 games in the batch had < 30 reviews and 0 playtime). All were predicted 0.
- Borderline zone (~11 games, P_blend ∈ [0.21, 0.81]): To balance precision and recall around the ~15% expected positive rate, I kept the threshold near the upper part of the borderline band (~0.45–0.47) and made three explicit domain-based judgment calls:
  - Solarix (284990, P_blend = 0.66) → 1: 2015 release (high age multiplier), Metacritic score present (47), and massive bundle/key dilution (455 total reviews vs. only 184 store recommendations).
  - REDCON (449710, P_blend = 0.47, RF = 0.69) → 1: 2016 release with 735 reviews and 6 peak CCU—right above the ~50k threshold under a 2016 Boxleiter multiplier (~60×–70×).
  - The Last Plague: Blight (1564600, P_blend = 0.47, GB = 0.36) → 0: Despite 741 reviews and 65 peak CCU, it released in October 2024 at $16.99. At typical 2024 Early Access multipliers (~25×–35×), 741 reviews corresponds to ~18k–26k owners—mirroring training negatives like Heart of the Machine (2025, 678 reviews, 70 CCU, success = 0) and Priest Simulator (2024, 810 reviews, success = 0).
  - Rhome (1062060, P_blend = 0.81) → 0 (manual override): Although the ensemble scored it high because it is free with 727 reviews, it is a short SMU Guildhall student game from 2020 with 0 peak CCU and 0 average playtime; I treated it as a potential false positive where free student projects get unusually high review rates relative to SteamSpy-tracked owners.
  - Wilmot's Warehouse (839870, P_blend = 0.21) → 1 (manual override): Although it only has 482 reviews (2019, $14.99), it has avg_playtime_minutes = 331 (non-zero SteamSpy playtime), was published by Finji, and had broad visibility/bundle distribution (e.g., Humble Choice/Indie bundles), pushing it over the line.

4. Typical Positive (1) vs. Negative (0) Examples

| AppID | Game | Release | Price | Total Reviews | Recs | Peak CCU | Playtime (m) | P_blend | Pred | Rationale |
|---|---|---|---|---|---|---|---|---|---|---|
| 1172380 | STAR WARS Jedi: Fallen Order | 2019-11 | $39.99 | 154,840 | 134,190 | 1,125 | 1,180 | 0.98 | 1 | Unambiguous AAA hit; massive reviews, CCU, playtime, Metacritic (81). |
| 1987080 | Inside the Backrooms | 2022-06 | $6.99 | 44,769 | 37,085 | 348 | 0 | 0.97 | 1 | Viral co-op indie; 44.8k reviews guarantees far above 50k owners even with 0 reported playtime. |
| 211600 | Thief Gold | 2012-05 | $6.99 | 3,789 | 3,104 | 30 | 0 | 0.96 | 1 | 2012 catalog classic (Metacritic 92) with 3.8k reviews; 100% positive regime in training. |
| 340350 | Quintet | 2015-05 | $0.00 | 358 | 0 | 1 | 40 | 0.84 | 1 | Typical low-review positive: free + 10 years old + non-zero SteamSpy playtime (40 min). |
| 449710 | REDCON | 2016-04 | $14.99 | 735 | 689 | 6 | 0 | 0.47 | 1 | Borderline positive: 2016 release with 735 reviews and steady residual CCU (6). |
| 1564600 | The Last Plague: Blight | 2024-10 | $16.99 | 741 | 680 | 65 | 0 | 0.47 | 0 | Borderline negative: very recent 2024 paid release; ~25–35× multiplier leaves it below 50k owners. |
| 497780 | Recursed | 2016-09 | $7.99 | 565 | 533 | 1 | 0 | 0.29 | 0 | Borderline negative: niche cult puzzle game with high rec_ratio (0.94, little key dilution), 0 playtime, and low CCU. |
| 589940 | Eye of the Temple | 2021-10 | $19.99 | 400 | 367 | 1 | 0 | 0.11 | 0 | Typical mid-tier negative: 2021 VR game at $19.99 with 400 reviews (~10k–15k owners). |
| 2777630 | Echoes of The Backrooms | 2024-08 | $9.99 | 27 | 0 | 0 | 0 | <0.02 | 0 | Typical clear negative: recent small release with <30 reviews, 0 CCU, 0 playtime. |
| 2743430 | Brick Blaster | 2024-02 | $3.99 | 0 | 0 | 0 | 0 | <0.01 | 0 | Zero reviews, zero engagement, zero external signals. |
