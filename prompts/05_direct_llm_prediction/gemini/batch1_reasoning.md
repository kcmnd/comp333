# Gemini 4 Neon Direct LLM: Batch 1 reasoning

Chat URL: https://gemini.google.com/app/2eedb9e79c9b594d

## Follow-up prompt (sent verbatim)

Explain in detail how you made your predictions for this batch of 100 test games: what patterns, features, thresholds, or heuristics you relied on, whether you ran any code or calculations (and if so, what it did), and why you predicted 1 vs 0 for typical positive and negative examples.

## Collapsed code from original prediction turn ("Show code")

```text
Hide code
Gemini said
Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_1.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Train columns:", train.columns.tolist())
print("Test columns:", test.columns.tolist())
print("\nTrain target distribution:")
print(train['success'].value_counts(dropna=False))
print(train['success'].value_counts(normalize=True))
print("\nTrain head:")
print(train.head(5))
print("\nTrain info:")
print(train.info())
print("\nTest info:")
print(test.info())


Code output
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
     appid                 name release_date  price_usd  required_age  dlc_count  achievements platforms  n_languages                                                genres                                                                top_tags                                                    developers              publishers                                                                                                                                       short_description  reviews_positive  reviews_negative  recommendations  metacritic_score  peak_ccu  avg_playtime_minutes  success
0  1653520        Project Delta   2023-06-15       9.99             0          0             0         W            1                Action; Adventure; Indie; Early Access  Procedural Generation; Metroidvania; 2D Platformer; Retro; Exploration                                              Flying Fire, LLC        Flying Fire, LLC     Explore all possible realities as you try and save the universe from the Darkness in this unique Procedurally Designed Mega Metroidvania Adventure.                 2                 1                0                 0         0                     0        0
1   339000      Ukrainian Ninja   2014-12-23       0.00             0          0            12         W            2                                 Action; Casual; Indie                        Indie; Action; Casual; Platformer; Side Scroller  Michael Kissinger; Marco Hulden; Shaun Egan; Joshua Marks; D   Dragon Fire Games Inc       Ukrainian Ninja is a multiplayer platformer game for Windows. The Ninja shoots and slashes, using weapons sold by the trader to clear each world.               593               183                0                 0         1                    95        1
2  2415430     DRAFTYCAR Legacy   2023-07-21       6.99             0          0             0         W            1  Action; Casual; Racing; Simulation; Sports; Strategy                               Racing; Strategy; Sports; Sandbox; Arcade                                               Bryan Blackford           Speedway Labs   DRAFTYCAR is a fast-paced racing game simulating the art of professional stockcar drafting. Tweak the physics to your liking and immerse yourself in…                19                 3                0                 0         0                     0        0
3  2625930  Dreaming Dead Dance   2023-10-31       2.99             0          0             0         W            1                                                Action                                                                     NaN                                                     Robin Tea               Robin Tea  Survive as long as possible from an onslaught of hundreds hiding in the dark in this rogue-lite survival game. Augment your spells together to create…                 0                 0                0                 0         0                     0        0
4   538410        Chicken Chase   2016-10-05       2.99             0          0             0         W            1                                         Casual; Indie                                                       Indie; Casual; VR                                                     Kalan Ray  VKTRY Creative Studios           Chase Chickens in VR! They will run away from you and keep hatching more chicks until you free them. But, don't let the coop get too crowded!                 5                 2                0                 0         0                     0        0

Train info:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 400 entries, 0 to 399
Data columns (total 21 columns):
 #   Column                Non-Null Count  Dtype  
---  ------                --------------  -----  
 0   appid                 400 non-null    int64  
 1   name                  400 non-null    object 
 2   release_date          400 non-null    object 
 3   price_usd             400 non-null    float64
 4   required_age          400 non-null    int64  
 5   dlc_count             400 non-null    int64  
 6   achievements          400 non-null    int64  
 7   platforms             400 non-null    object 
 8   n_languages           400 non-null    int64  
 9   genres                399 non-null    object 
 10  top_tags              358 non-null    object 
 11  developers            399 non-null    object 
 12  publishers            392 non-null    object 
 13  short_description     400 non-null    object 
 14  reviews_positive      400 non-null    int64  
 15  reviews_negative      400 non-null    int64  
 16  recommendations       400 non-null    int64  
 17  metacritic_score      400 non-null    int64  
 18  peak_ccu              400 non-null    int64  
 19  avg_playtime_minutes  400 non-null    int64  
 20  success               400 non-null    int64  
dtypes: float64(1), int64(12), object(8)
memory usage: 65.8+ KB
None

Test info:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 100 entries, 0 to 99
Data columns (total 20 columns):
 #   Column                Non-Null Count  Dtype  
---  ------                --------------  -----  
 0   appid                 100 non-null    int64  
 1   name                  100 non-null    object 
 2   release_date          100 non-null    object 
 3   price_usd             100 non-null    float64
 4   required_age          100 non-null    int64  
 5   dlc_count             100 non-null    int64  
 6   achievements          100 non-null    int64  
 7   platforms             100 non-null    object 
 8   n_languages           100 non-null    int64  
 9   genres                99 non-null     object 
 10  top_tags              91 non-null     object 
 11  developers            100 non-null    object 
 12  publishers            99 non-null     object 
 13  short_description     100 non-null    object 
 14  reviews_positive      100 non-null    int64  
 15  reviews_negative      100 non-null    int64  
 16  recommendations       100 non-null    int64  
 17  metacritic_score      100 non-null    int64  
 18  peak_ccu              100 non-null    int64  
 19  avg_playtime_minutes  100 non-null    int64  
dtypes: float64(1), int64(11), object(8)
memory usage: 15.8+ KB
None


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_1.csv')

for df in [train, test]:
    df['total_reviews'] = df['reviews_positive'] + df['reviews_negative']
    df['release_dt'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['release_year'] = df['release_dt'].dt.year + (df['release_dt'].dt.dayofyear / 365.25)
    df['is_free'] = (df['price_usd'] == 0).astype(int)
    df['has_f2p_genre'] = df['genres'].fillna('').str.contains('Free to Play', case=False).astype(int)

print("Max release date in train:", train['release_dt'].max(), "test:", test['release_dt'].max())
print("Min release date in train:", train['release_dt'].min(), "test:", test['release_dt'].min())

print("\n--- Summary of total_reviews by success ---")
print(train.groupby('success')['total_reviews'].describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\n--- Summary of recommendations by success ---")
print(train.groupby('success')['recommendations'].describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\n--- Summary of avg_playtime_minutes by success ---")
print(train.groupby('success')['avg_playtime_minutes'].describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\n--- Summary of peak_ccu by success ---")
print(train.groupby('success')['peak_ccu'].describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\n--- Summary of price_usd by success ---")
print(train.groupby('success')['price_usd'].describe())

print("\n--- Cross-tab of avg_playtime_minutes > 0 vs success ---")
print(pd.crosstab(train['avg_playtime_minutes'] > 0, train['success']))

print("\n--- Cross-tab of recommendations > 0 vs success ---")
print(pd.crosstab(train['recommendations'] > 0, train['success']))

print("\n--- Cross-tab of total_reviews >= 100 vs success ---")
print(pd.crosstab(train['total_reviews'] >= 100, train['success']))


Code output
Max release date in train: 2025-02-28 00:00:00 test: 2025-02-05 00:00:00
Min release date in train: 2012-03-16 00:00:00 test: 2012-12-05 00:00:00

--- Summary of total_reviews by success ---
         count          mean            std  min     5%   10%    25%    50%     75%     90%       95%        max
success                                                                                                         
0        340.0     62.347059     157.353097  0.0   0.00   0.9    4.0   14.0    44.0   160.7    261.45     1544.0
1         60.0  36906.483333  254035.692139  2.0  17.45  99.0  349.5  873.5  3429.5  9899.9  18906.20  1969962.0

--- Summary of recommendations by success ---
         count          mean            std  min   5%  10%  25%    50%     75%     90%       95%        max
success                                                                                                    
0        340.0     33.964706     125.129544  0.0  0.0  0.0  0.0    0.0     0.0   122.1    206.10     1158.0
1         60.0  33300.850000  232560.803039  0.0  0.0  0.0  0.0  609.5  2781.0  7990.6  13506.75  1803063.0

--- Summary of avg_playtime_minutes by success ---
         count        mean          std  min   5%  10%  25%  50%     75%    90%      95%      max
success                                                                                          
0        340.0   17.108824   153.362402  0.0  0.0  0.0  0.0  0.0    0.00    0.0     0.00   2415.0
1         60.0  653.833333  2690.855218  0.0  0.0  0.0  0.0  3.5  290.75  850.1  1540.55  19323.0

--- Summary of peak_ccu by success ---
         count         mean           std  min   5%  10%  25%  50%    75%    90%     95%       max
success                                                                                           
0        340.0     0.702941      4.409362  0.0  0.0  0.0  0.0  0.0   0.00    1.0    2.00      70.0
1         60.0  2002.133333  15189.630157  0.0  0.0  0.0  0.0  4.0  41.25  172.5  230.15  117698.0

--- Summary of price_usd by success ---
         count      mean        std  min   25%   50%    75%    max
success                                                           
0        340.0  6.806147   7.549666  0.0  1.99  4.99   9.99  69.99
1         60.0  9.756500  10.964946  0.0  0.94  7.49  15.24  49.99

--- Cross-tab of avg_playtime_minutes > 0 vs success ---
success                 0   1
avg_playtime_minutes         
False                 324  30
True                   16  30

--- Cross-tab of recommendations > 0 vs success ---
success            0   1
recommendations         
False            301  19
True              39  41

--- Cross-tab of total_reviews >= 100 vs success ---
success          0   1
total_reviews         
False          292   6
True            48  54


Python
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 200)
pd.set_option('display.width', 250)

train = pd.read_csv('train_examples.csv')
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
train['rev_ratio'] = train['reviews_positive'] / (train['total_reviews'] + 1e-9)
train['rec_diff'] = train['total_reviews'] - train['recommendations']

cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'dlc_count', 'achievements', 'n_languages', 'success']

print("=== ALL SUCCESS=1 GAMES WITH total_reviews < 1000 ===")
print(train[(train['success']==1) & (train['total_reviews'] < 1000)][cols].sort_values('total_reviews'))

print("\n=== ALL SUCCESS=0 GAMES WITH total_reviews >= 100 OR avg_playtime_minutes > 0 OR peak_ccu >= 5 ===")
print(train[(train['success']==0) & ((train['total_reviews'] >= 100) | (train['avg_playtime_minutes'] > 0) | (train['peak_ccu'] >= 5))][cols].sort_values('total_reviews', ascending=False))


Code output
=== ALL SUCCESS=1 GAMES WITH total_reviews < 1000 ===
       appid                                      name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  dlc_count  achievements  n_languages  success
91   1374590                               Monsterwolf   2020-08-11       0.99              2                 0                 2                0         0                     0                 0          0             7            1        1
145  2813290                               Spiderbro 2   2024-02-27       0.00              5                 4                 1                0         0                     0                 0          1             0            1        1
124  1150820                                   Delphyq   2021-10-19      14.99              7                 1                 6                0         0                     0                 0          0             0            1        1
208  2600790                                    SAMUZA   2024-01-09       0.00             18                18                 0                0         1                     0                 0          0            25            2        1
392  1361660                                Alas Astra   2021-12-26       0.00             34                24                10                0         0                     0                 0          0             0            1        1
108  1232100                                 BroodStar   2022-06-15      10.99             90                86                 4                0         0                     0                 0          1            79            1        1
300  1284080                               Legion Gold   2020-07-09       9.99            100                83                17                0         5                     0                 0          0             0            1        1
292   234510     Rising Storm Game of the Year Edition   2013-05-30       2.99            107               106                 1                0         0                     0                82          0             0            6        1
100   354920                                    Pester   2015-08-21       0.99            118                64                54                0         0                   202                 0          0             0            1        1
68    467310                Rogue Port - Red Nightmare   2016-05-09       4.99            133               104                29                0       106                   311                 0          0            11            1        1
298   369040                      Yargis - Space Melee   2015-06-30       2.99            226               135                91                0         0                     0                 0          2             9            1        1
147   208110                       Myst V: End of Ages   2012-03-16       9.99            243               156                87              221         3                     0                80          0             0            8        1
302   794820  Knights of Pen and Paper 2: Free Edition   2018-02-21       0.00            252               157                95                0         0                     0                 0          0            33            8        1
196   504920                           39 Days to Mars   2018-04-25      19.99            310               265                45              219         0                   339                71          0            23           12        1
326   998660                                Sopwith VR   2018-12-26       0.00            339               290                49                0         1                     0                 0          0             0            1        1
230  1978330                              Life Gallery   2023-01-12       2.99            353               292                61              311         1                     0                 0          0            10           10        1
233   304580         CITYCONOMY: Service for your City   2015-12-02       9.99            422               210               212              245         1                     0                 0          0            25           13        1
129   490230                               SWARMRIDERS   2016-06-15       0.00            486               431                55                0         1                     0                 0          1             4          103        1
316   306700                             Iron Fisticle   2014-09-16       8.99            488               410                78              334         0                     0                 0          0            31            1        1
14     39520                    The Guild Gold Edition   2014-09-09       9.99            540               398               142              494        12                   160                82          0             0            2        1
55   2423300                   迷宮校舎 | School Labyrinth   2024-02-21       6.99            674               561               113              614        16                   218                 0          0             9            6        1
295  1761780             Creepy Tale 3: Ingrid Penance   2023-03-09       4.99            707               657                50              605        11                   670                 0          1            33            8        1
320   324260                               VoidExpanse   2015-04-02      14.99            745               531               214              557         3                  1684                59          2            35            1        1
261  1243140             Hellpoint: The Thespian Feast   2020-02-20       0.00            765               535               230                0         0                     0                 0          0             0           10        1
77   1010860                             Hide and Seek   2019-02-01       0.99            768               473               295              570         0                     0                 0          0             0            7        1
1     339000                           Ukrainian Ninja   2014-12-23       0.00            776               593               183                0         1                    95                 0          0            12            2        1
105   508840                              Broken Armor   2016-08-01       0.99            790               656               134              741         4                     0                 0          0            22            1        1
9    2757350                              Spy Alliance   2024-08-08       1.99            799               551               248              657         0                     0                 0          0            55            1        1
80    822800                                  Soulfire   2020-08-03       6.99            844               604               240              237         0                    42                 0          1             0            2        1
388   338000                                   Echoes+   2015-01-15       0.00            858               791                67                0         1                     7                 0          0            25            1        1
241   616700     Rage of Car Force: Car Crashing Games   2020-07-30       0.00            889               660               229                0         0                    31                 0          0             0           13        1
249   334070                                    Hektor   2015-03-13       9.99            966               602               364              330         0                   289                55          0            16            1        1
152   391070                                Stellar 2D   2015-07-30       0.99            972               397               575              744         0                   253                 0          0             0            1        1

=== ALL SUCCESS=0 GAMES WITH total_reviews >= 100 OR avg_playtime_minutes > 0 OR peak_ccu >= 5 ===
       appid                                   name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  dlc_count  achievements  n_languages  success
54   1913210                     AEW: Fight Forever   2023-06-29      39.99           1544               886               658             1158        10                     0                 0         19            38            7        0
136  1374970                              Moonscars   2022-09-27      19.99           1157               962               195              917         3                   285                 0          0            34            9        0
399   664180                        Draw Puzzle 画之谜   2017-08-04       4.99            908               885                23              759         1                     0                 0          0           272           15        0
391   206370  Tales From Space: Mutant Blobs Attack   2012-08-15       2.49            891               815                76              516        11                     7                83          0            14            6        0
329   950620         Priest Simulator: Vampire Show   2024-12-05      19.99            810               776                34              665         2                     0                 0          2            26            2        0
72   2001070                   Heart of the Machine   2025-01-31      29.99            678               631                47              640        70                  1279                 0          0           145            9        0
238   883100                     360 No Scope Arena   2018-09-06       0.99            637               569                68              446         0                     2                 0          0             0            1        0
148  1585020                               JUNKPUNK   2021-11-12      15.99            592               435               157              548         6                  2415                 0          0             0           10        0
29   2552310                            Dungeon Inn   2024-11-13      12.99            469               442                27              403         0                     0                 0          0             0            5        0
350   975950                                  Effie   2020-01-28      19.99            448               336               112              103         2                     0                70          0            26            4        0
53   1174400            Togainu no Chi ~Lost Blood~   2020-02-25       9.99            404               390                14              382        17                     0                 0          0            16            1        0
5     300260                     Planetoid Pioneers   2018-02-08      19.99            388               243               145              351         0                     0                 0          1             1            3        0
209   355860              Albino Lullaby: Episode 1   2015-09-14      14.99            376               264               112              251         0                     0                 0          2            28            1        0
353   761350           Booth: A Dystopian Adventure   2020-07-22       9.99            359               327                32              316         0                     0                 0          1            24            5        0
74    306630                           Civil War II   2014-07-03      39.99            328               257                71              276        19                     0                 0          1             0            3        0
322  1161160                       Talesshop Puzzle   2019-10-06       0.00            326               305                21                0         0                     0                 0          5             7            1        0
253   415950                        Yohjo Simulator   2015-11-17       4.99            270               144               126              238         0                     0                 0          0             0            1        0
183  1426280                      Hello Puppets! VR   2020-10-22      19.99            261               216                45              183         0                     0                 0          0             0            1        0
191   369830                             Toonstruck   2016-11-15       9.99            254               246                 8              238         0                     0                 0          0             0            1        0
126   374400                               VoiceBot   2015-06-04      19.99            248               160                88              173         0                    14                 0          0             0           18        0
22    427570                      Dawn of Andromeda   2017-05-04      29.99            239               105               134              187         0                     0                70          1            34            3        0
303  2004440                            Pocket City   2022-08-21       2.99            238               224                14              227         1                   289                 0          0             0           10        0
265  2377420                          Eris Dysnomia   2023-08-18      12.99            231               213                18              201         4                     0                 0          0             0            3        0
340  2276420                         Songs Of Death   2024-07-30       6.99            211               184                27              144         2                     0                 0          1            20            4        0
205   543980              Zombie Exodus: Safe Haven   2016-10-28       7.99            210               181                29              205         8                     0                 0          7            41            1        0
348   490870                             Weird Hero   2016-11-18       3.99            203               140                63              173         0                   142                 0          0            15            2        0
304   887970                     Generation Streets   2020-02-10       0.00            202               151                51                0         0                     0                 0          1             4            2        0
341  1646350                                   夏恋幻梦   2022-08-18       4.99            193               180                13                0         2                     0                 0          3            26            1        0
366  1520840        Ms. Han's After-School Tutoring   2021-08-19       0.00            192                83               109              142         2                     0                 0          0             0            6        0
88    691080                       3D Hardcore Cube   2017-08-22       2.99            191               106                85              150         0                     0                 0          0          1596           27        0
179  1215280                          Mask of Mists   2020-04-09      14.99            180               153                27              145         0                     0                 0          0            15            3        0
264  2472550                         Conquistadorio   2023-10-22       9.99            174               125                49              136         0                     0                 0          0            16           28        0
151  2024390                         Mato Anomalies   2023-03-10      14.99            172               122                50              110         2                     0                 0          6            56            8        0
58   1344530                                vrkshop   2021-12-18      19.99            167               140                27              158         0                     0                 0          0            22            1        0
276  1983690                      Forest Camp Story   2022-11-27       8.99            160               142                18              150         5                   267                 0          0             6           10        0
189  2968170                   Hazing - Night Shift   2024-05-28       5.99            148               108                40              135         0                     0                 0          0             6            7        0
192   638930                              Dal Segno   2017-06-30      39.99            147               134                13              127         3                    16                 0          0             0            2        0
174  1608680                        Midnight Driver   2021-12-20       3.99            135                94                41              130         0                     0                 0          0             0            1        0
251   765650                            TSUKUMOHIME   2018-01-24       0.00            134                96                38                0         0                     0                 0          0            35            3        0
227   320310                     World Truck Racing   2014-09-16       4.99            132                40                92                0         0                    14                 0          0             0            1        0
394   391340    Ferrum's Secrets: Where Is Grandpa?   2015-08-14       0.69            132                56                76                0         0                     0                 0          1            20            1        0
119  1965610                                Froggie   2022-11-04       0.69            129               124                 5              119         0                     0                 0          0           100            2        0
106   510590                            D: The Game   2016-10-27       5.99            129               112                17              122         0                     0                 0          0             0            1        0
30   2888360                     Sex Universe [18+]   2024-05-11       9.99            123                86                37              123         0                     0                 0          0            21           30        0
223   822040                     Super Volley Blast   2018-11-01       9.99            113               104                 9              101         4                    50                 0          0            25            9        0
141   454220                  The Temporal Invasion   2016-07-04       6.99            108                77                31                0         0                   292                 0          0            12            1        0
184   850820                             祛魅·教化（祛魅1）   2018-05-08       0.99            107                79                28                0         0                     0                 0          2             6            1        0
17   2504380          Survival Nation: Lost Horizon   2024-04-15      14.99            104                66                38                0         0                     0                 0          0            65            9        0
242   590870                              Planetoid   2017-02-24       0.49             84                45                39                0         0                   338                 0          0             0            1        0
239  1998980            Peppa Pig: World Adventures   2023-03-17      39.99             63                54                 9                0         6                     0                 0          0            12           14        0
334  2340510                           Moon's Creed   2025-02-28       9.59             63                58                 5                0        14                     0                 0          0            58            4        0
307   956500    Bow to Blood: Last Captain Standing   2019-04-02       0.00             61                53                 8                0         0                    26                 0          0            33            1        0
385  2546110           Color of My Sound - Volume 1   2024-08-28       8.00             55                50                 5                0         7                     0                 0          0            14            5        0
226  1674530              Feudal Baron: King's Land   2024-10-23      19.99             45                23                22                0        22                     0                 0          1            15           12        0
201  2175450                          Rhythm Stones   2022-10-25       6.74             24                18                 6                0         0                   381                 0          0            22            2        0


Python
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 200)
pd.set_option('display.width', 250)

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_1.csv')

for df in [train, test]:
    df['total_reviews'] = df['reviews_positive'] + df['reviews_negative']

cols_tr = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'success']
print("=== ALL SUCCESS=1 GAMES WITH total_reviews >= 1000 ===")
print(train[(train['success']==1) & (train['total_reviews'] >= 1000)][cols_tr].sort_values('total_reviews'))

print("\n=== TEST BATCH 1: ALL 100 GAMES SORTED BY total_reviews DESC ===")
cols_te = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score']
print(test[cols_te].sort_values('total_reviews', ascending=False).head(50))


Code output
=== ALL SUCCESS=1 GAMES WITH total_reviews >= 1000 ===
       appid                                            name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  success
289  1435670                                   Song of Farca   2021-07-21      19.99           1118               920               198              918         5                   348                 0        1
199   284050                                      Sanitarium   2014-10-29      12.99           1168              1092                76             1051         4                     0                 0        1
215   556820                               Warbands: Bushido   2017-09-15       0.00           1192               830               362              787         4                   840                 0        1
359  1178160                          Blackjack Championship   2020-08-25       0.00           1486               978               508                0        74                    62                 0        1
46    269050                                       Year Walk   2014-03-06       5.99           1988              1801               187             1228         0                     0                87        1
84    203650               Sonic the Hedgehog 4 - Episode II   2012-05-15       4.99           2017              1500               517             1470         6                     0                54        1
390   758370                                Through the Ages   2018-03-26      15.99           2151              1960               191             1998       111                     0                 0        1
342  1364210                                City Bus Manager   2024-06-25      29.99           2208              2023               185             1872       271                     0                 0        1
123  1173800                                FINAL FANTASY IV   2021-09-08      17.99           2270              2064               206             2112        82                     0                 0        1
166  1368820       RollerCoaster Tycoon® 3: Complete Edition   2020-09-24      19.99           2342              2044               298             2053       172                   102                 0        1
232  2307350                               Into the Radius 2   2024-07-24      39.99           2705              2143               562             2497        48                   391                 0        1
37    296710                                        Monstrum   2015-05-20      17.99           3407              3095               312             2841        29                   120                 0        1
311   312610                                    METAL SLUG X   2014-10-02       7.99           3497              3086               411             2761        24                   171                 0        1
197   574980                           Them's Fightin' Herds   2020-04-30      19.99           4397              3580               817             3222        32                   114                 0        1
194   985830                                        SUCCUBUS   2021-10-05      24.99           4773              3682              1091             4544        15                   329                 0        1
202   207490                                 Rayman® Origins   2012-03-29      19.99           4889              4598               291             4561        37                   259                86        1
306   250340                                       Blockland   2013-12-16       9.99           5565              4071              1494             3361        25                  1533                 0        1
8    1150760                                       Gloomwood   2022-09-05      19.99           6160              5856               304             5656        70                     0                 0        1
203  1608070         CRISIS CORE –FINAL FANTASY VII– REUNION   2022-12-13      49.99           7128              6411               717             5426       146                     0                 0        1
33    675260  Batman: The Enemy Within - The Telltale Series   2017-08-08      10.04           8988              8258               730             7642        39                   619                79        1
268   247000               Talisman: Digital Classic Edition   2014-02-25       0.00           9579              7509              2070             5351       197                  1147                 0        1
163  1353230                             Bomb Rush Cyberfunk   2023-08-18      39.99          12788             12541               247            11128       228                     0                 0        1
383   233720                               Surgeon Simulator   2013-04-19       9.99          16420             13514              2906            13344        13                   296                71        1
210   774861                                  Project Winter   2019-05-23       9.99          18874             15621              3253            13459        53                     0                 0        1
198  2138710                                            Sifu   2023-03-28      15.99          19518             18046              1472            14414       401                   941                81        1
347   644560                                          Mirror   2018-04-19       0.79          82973             80419              2554            74413       177                  8334                 0        1
379   271590                       Grand Theft Auto V Legacy   2015-04-13       0.00        1969962           1719950            250012          1803063    117698                 19323                96        1

=== TEST BATCH 1: ALL 100 GAMES SORTED BY total_reviews DESC ===
      appid                                                         name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score
11   582010                                        Monster Hunter: World   2018-08-08      29.99         485898            427283             58615           296655     35233                  8934                88
61  1592190                                                      BONELAB   2022-09-29      39.99          15736             12368              3368            14582       160                   793                 0
20   790710                                           World of Warplanes   2022-02-10       0.00           4974              3574              1400                0       130                 39250                69
1    227000                                                    Primordia   2012-12-05       9.99           3264              3159               105             2814         1                   244                 0
7    399670                                                 Game Corp DX   2015-10-02       0.74           3075              2702               373             2709         2                     0                 0
0    218060  BIT.TRIP Presents... Runner2: Future Legend of Rhythm Alien   2013-02-26      14.99           3046              2798               248             1606         3                   555                 0
3    313780                                                     Conarium   2017-06-06      19.99           2128              1644               484             1786         2                   204                71
4    325210                                                      Arctico   2022-02-15       9.99           2081              1499               582             1792        16                   160                 0
5    327640                                                     CaesarIA   2015-01-20       0.00           1433               834               599                0         4                   157                 0
9    492630                                   Bear With Me - Episode One   2016-08-08       0.00            978               856               122              478         0                   128                 0
16   702700                                            Super Bomberman R   2018-06-12      39.99            628               353               275              415         5                     0                 0
45  1226640                                           Pieces of my Heart   2020-12-21       9.99            377               313                64              377         1                     0                 0
14   675240                                        Shining Song Starnova   2018-09-13       7.49            331               313                18              309         0                     0                 0
29   964040                                                        Snood   2018-12-25       0.00            290               229                61                0        13                     0                 0
10   527420                                   Demon Hunter 3: Revelation   2016-12-01       1.49            289               259                30              189         4                     0                 0
34  1113780                                  Uncharted Tides: Port Royal   2019-08-29       3.74            195               163                32              125         1                     0                 0
8    467090                                            A Game of Changes   2016-06-02       0.99            182               124                58              108         0                   130                 0
52  1365760                                                       Defold   2021-01-28       0.00            177               153                24                0        13                     0                 0
81  2403340                                                         大科学家   2025-01-12       0.00            156               147                 9                0         9                     0                 0
86  2638100                                                  Fresh Story   2023-11-07       8.29            152               122                30              152        10                     0                 0
12   629030                                    Employee Recycling Center   2017-05-15       3.99            140                40               100              128         0                   297                 0
51  1345470                                             Lockheart Indigo   2020-07-31       0.00            129               127                 2                0         0                     0                 0
2    262980                                                       C-RUSH   2014-02-17       1.99            106                24                82                0         0                     0                 0
23   805500                                   Dokkaebi Hentai Adventures   2018-02-28       0.99            101                59                42                0         0                     0                 0
82  2421800                                            Lewd Puzzle [18+]   2023-06-17       9.99             99                74                25                0         0                   274                 0
83  2489370                                        Internet Cafe Creator   2023-08-29       5.99             86                60                26                0         0                     0                 0
17   705100                                            Marshmallow Melee   2017-10-06      14.99             82                68                14                0         1                     8                 0
24   827420                                                  Coin Pusher   2019-02-13       0.55             79                43                36                0         0                     0                 0
84  2511050                              Brazen Blaze -3vs3 Brawl Arena-   2024-07-18      14.99             77                64                13                0         1                     0                 0
50  1309780                                          MODERN NAVAL COMBAT   2022-12-01      19.99             74                45                29                0         0                     0                 0
56  1458590                                        Anime Artist 3: Harem   2020-11-19       1.99             70                60                10                0         0                     0                 0
97  3191720                                           Sea Of Radiation 2   2024-11-29       5.99             66                61                 5                0         5                     0                 0
47  1245500                                                Break the Web   2020-03-24       1.99             60                42                18                0         0                     0                 0
46  1239490                      LOVE - A Puzzle Box Filled with Stories   2020-10-21       9.99             54                49                 5                0         0                     0                 0
58  1523670                                                         Eggy   2021-07-20       4.99             44                40                 4                0         0                     0                 0
22   801870                                                        Ramen   2018-03-30       7.99             43                31                12                0         0                     0                 0
36  1175060                                              Human Simulator   2020-01-12       9.99             40                28                12                0         1                     0                 0
54  1407080                                                 Fisti-Fluffs   2021-09-23      19.99             38                25                13                0         0                     0                 0
80  2326050                                                    Dethroned   2024-05-26      19.99             37                33                 4                0         0                     0                 0
75  2266780                                                    Ascendant   2025-01-31       9.99             37                31                 6                0         2                     0                 0
19   752050                                        Virtual Reality Girls   2017-11-25      11.99             35                17                18                0         0                     0                 0
6    388680                              Unfinished - An Artist's Lament   2015-08-04       4.99             34                23                11                0         0                     0                 0
44  1222540                               Gastova: The Witches of Arkana   2022-12-06      14.99             30                30                 0                0         0                     0                 0
57  1474550                                                     Hexteria   2021-08-30       5.99             27                25                 2                0         0                     0                 0
71  2224400                                     BBirthday - Visual Novel   2023-01-20       7.49             22                22                 0                0         0                     0                 0
28   909830                                 Color by Number - Pixel Draw   2018-08-22       1.99             22                15                 7                0         1                     0                 0
26   877940                                                     Gekraxel   2019-08-30       0.00             21                19                 2                0         0                     0                 0
27   899990                                                LVN Fake News   2018-08-21       2.49             19                 4                15                0         0                     0                 0
33  1022610                                         Alchemic Dungeons DX   2019-02-14       7.99             19                17                 2                0         0                     0                 0
37  1188460                                               Gravity Escape   2024-09-08       6.99             18                18                 0                0         0                     0                 0


Python
import pandas as pd
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 250)

test = pd.read_csv('test_batch_1.csv')
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
cols_te = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'dlc_count', 'achievements', 'n_languages']
print("=== TEST BATCH 1: BOTTOM 50 GAMES SORTED BY total_reviews DESC ===")
print(test[cols_te].sort_values('total_reviews', ascending=False).tail(50))


Code output
=== TEST BATCH 1: BOTTOM 50 GAMES SORTED BY total_reviews DESC ===
      appid                                                                      name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  dlc_count   
55  1454650                                                                     Kanso   2022-01-25       4.99             18                18                 0                0         0                     0                 0          0  \
96  3169660                                                            Looney Landers   2025-02-05       7.99             16                13                 3                0         1                     0                 0          1   
65  1906150                                                             Pixel Trouble   2022-03-02       4.99             15                13                 2                0         0                     0                 0          0   
70  2213450                                                               Hell Runner   2022-12-08       5.99             15                15                 0                0         0                     0                 0          1   
91  2850410  ULTIMATE ARMORED TURBODRIFTER ~ SaGa Chapter 2 ~【TANK AUTHORITY WOLFRAM】   2024-09-30       4.99             15                15                 0                0         0                     0                 0          0   
42  1215650                                                    William's Love Prelude   2020-01-06       9.99             14                11                 3                0         0                     0                 0          0   
32  1012390                                                    Fruitlockers Reborn! 2   2019-01-23       3.99             14                 8                 6                0         0                     0                 0          0   
66  1907280                                                               Collab Ball   2023-01-10       2.99             13                13                 0                0         0                     0                 0          0   
77  2303500                                                          MF-01 Aerostrike   2023-07-31       5.99             13                13                 0                0         0                     0                 0          0   
38  1200430                                                                  Sick Way   2019-12-10       0.99             12                 7                 5                0         0                     0                 0          0   
69  2135890                                                   Planet Barren Objective   2022-09-26       2.99             11                10                 1                0         0                     0                 0          0   
48  1265460                                     Defenders: Survival and Tower Defense   2020-06-30       4.99             11                11                 0                0         0                     0                 0          0   
39  1202120                                              Fateful End: True Case Files   2020-11-03       9.99             10                 6                 4                0         0                     0                 0          0   
43  1216150                                                             Hell's Pharma   2020-01-17       4.99             10                10                 0                0         0                     0                 0          0   
35  1131680                                                                      PPDD   2019-08-14       2.99             10                 9                 1                0         0                     0                 0          0   
95  3138640                                                              President 47   2024-09-30       0.99              9                 8                 1                0         0                     0                 0          0   
85  2598110                                                            Fusing Noracam   2023-10-20       5.99              8                 7                 1                0         0                     0                 0          0   
40  1202360                                                      VR Gigapixel Gallery   2020-07-01       0.00              8                 7                 1                0         0                     0                 0          0   
18   722600                                                   The Last Monster Master   2017-09-28       6.99              8                 6                 2                0         0                     0                 0          0   
53  1398110                                                         Space Pirate King   2023-03-10       5.99              8                 5                 3                0         0                     0                 0          0   
90  2844320                                                     SUPER BATTLE POLYCARS   2024-06-27       9.99              7                 7                 0                0         0                     0                 0          0   
21   796920                                                                  Xenoform   2018-07-31      16.99              7                 4                 3                0         0                     0                 0          0   
89  2757400                                               Iron Trails: Outlaw Pursuit   2024-11-14      17.99              6                 2                 4                0         0                     0                 0          0   
64  1878670                                                                 No Way Up   2022-06-12       1.99              6                 5                 1                0         0                     0                 0          0   
59  1525560                                                       A Knights Adventure   2021-02-05       0.00              6                 6                 0                0         0                     0                 0          0   
13   673870                                                     Math Combat Challenge   2017-11-03       5.99              6                 5                 1                0         0                     0                 0          0   
15   693310                                                                     Bomsy   2017-11-02       3.99              6                 4                 2                0         0                     0                 0          0   
67  1928330                            Adventures of Samuel: The Worst Game Ever Made   2022-03-23       4.99              5                 5                 0                0         0                     0                 0          0   
87  2646350                                           幽谷战域 Mystic Valley Battleground   2023-10-30       3.99              5                 4                 1                0         0                     0                 0          0   
63  1783910                                                   Adventures Of Two Foxes   2021-10-27       4.99              5                 5                 0                0         0                     0                 0          0   
60  1533410                                                        Mollycoddle Mayhem   2022-07-14      13.99              5                 4                 1                0         0                     0                 0          0   
76  2298990                                                Web Crawlies {Multiplayer}   2023-02-10       0.99              4                 3                 1                0         0                     0                 0          0   
30   973260                                                                    Aurora   2018-12-27       2.99              3                 1                 2                0         0                     0                 0          0   
99  3324640                                                          The Grave Keeper   2024-11-24       0.99              3                 1                 2                0         1                     0                 0          0   
72  2243660                          Cursed Fables: Twisted Tower Collector's Edition   2022-12-16      13.99              3                 3                 0                0         0                     0                 0          0   
49  1308270                                                         In-Home Streaming   2020-06-09       4.99              3                 1                 2                0         0                     0                 0          0   
94  3030620                                                            Kappa's Asylum   2024-07-30       4.99              2                 1                 1                0         0                     0                 0          0   
98  3245900                                                              POKER BATTLE   2024-10-13       1.99              2                 0                 2                0         0                     0                 0          0   
25   873330                                                Color by Numbers - Flowers   2018-07-10       4.99              2                 2                 0                0         0                     0                 0          0   
78  2307760                                                              Bedrock High   2023-03-10       4.99              2                 2                 0                0         0                     0                 0          0   
93  2928270                                                                 TIME SOUL   2024-11-15       9.99              2                 1                 1                0         0                     0                 0          0   
73  2254860                                   Inexplicable Geeks #RestoreTheMillerCut   2023-07-20       0.99              1                 0                 1                0         0                     0                 0          0   
41  1211070                                                                  Ephemera   2020-07-10       7.99              1                 1                 0                0         0                     0                 0          0   
92  2883650                                                      Yez- The Dark Amulet   2024-09-11      12.99              1                 1                 0                0         0                     0                 0          0   
79  2322530                                                         Archery Battle VR   2023-03-31       1.99              0                 0                 0                0         0                     0                 0          0   
31  1002900                                                   TIGER MAGNET LINK KNIFE   2019-04-19       2.99              0                 0                 0                0         0                     0                 0          0   
68  2014240                                                          Lymph City Blues   2022-10-07       3.49              0                 0                 0                0         0                     0                 0          0   
88  2700550                                                               Urban Chase   2024-02-23       8.99              0                 0                 0                0         0                     0                 0          0   
74  2259070                                                           RAISING TAIYAKI   2023-08-30       2.99              0                 0                 0                0         0                     0                 0          0   
62  1652940                                                                HopHeaders   2021-06-11       3.99              0                 0                 0                0         0                     0                 0          0   

    achievements  n_languages  
55             0           29  
96             0            1  
65             0          103  
70            18            1  
91            26            1  
42             0            1  
32             0            1  
66            11            9  
77            53            2  
38             0            1  
69            11            1  
48            24            1  
39             0            2  
43             0            1  
35             0            2  
95             9            1  
85             8            4  
40             0            1  
18            16            1  
53             0            2  
90            56            6  
21            37            1  
89             0           19  
64             8            1  
59             0            1  
13            41            1  
15            22            1  
67             0            1  
87            11            1  
63             0            2  
60            14            4  
76             0            1  
30             0            1  
99             6            4  
72             0            1  
49             0            1  
94             0            3  
98             0           13  
25             0            5  
78             0            1  
93            16            1  
73            31            1  
41            15            1  
92             0            1  
79             0            2  
31             0            1  
68             0            1  
88            15            2  
74            17            1  
62             0            1  


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_1.csv')

def featurize(df):
    X = pd.DataFrame(index=df.index)
    X['appid'] = df['appid']
    X['log_appid'] = np.log1p(df['appid'])
    
    dt = pd.to_datetime(df['release_date'], errors='coerce')
    ref_date = pd.Timestamp('2025-03-01')
    X['age_days'] = (ref_date - dt).dt.days.fillna(1000)
    X['release_year'] = dt.dt.year.fillna(2020)
    
    X['price_usd'] = df['price_usd']
    X['log_price'] = np.log1p(df['price_usd'])
    X['is_free'] = (df['price_usd'] == 0).astype(int)
    X['is_cheap'] = ((df['price_usd'] > 0) & (df['price_usd'] <= 2.99)).astype(int)
    
    X['reviews_pos'] = df['reviews_positive']
    X['reviews_neg'] = df['reviews_negative']
    X['total_reviews'] = df['reviews_positive'] + df['reviews_negative']
    X['log_total_reviews'] = np.log1p(X['total_reviews'])
    X['log_pos'] = np.log1p(df['reviews_positive'])
    X['log_neg'] = np.log1p(df['reviews_negative'])
    X['pos_ratio'] = np.where(X['total_reviews'] > 0, df['reviews_positive'] / X['total_reviews'], 0.5)
    
    X['recommendations'] = df['recommendations']
    X['log_rec'] = np.log1p(df['recommendations'])
    X['has_rec'] = (df['recommendations'] > 0).astype(int)
    
    # Non-Steam-store reviews (giveaways, bundles, F2P)
    X['rev_minus_rec'] = np.maximum(0, X['total_reviews'] - df['recommendations'])
    X['log_rev_minus_rec'] = np.log1p(X['rev_minus_rec'])
    X['rec_to_rev_ratio'] = np.where(X['total_reviews'] > 0, df['recommendations'] / X['total_reviews'], 0)
    X['high_rev_no_rec'] = ((X['total_reviews'] >= 100) & (df['recommendations'] == 0)).astype(int)
    
    # Estimated owners proxy: reviews * age/price/free factor
    # Older games & free games have higher owner-to-review ratios
    X['log_reviews_x_free'] = X['log_total_reviews'] * X['is_free']
    X['log_reviews_x_log_price'] = X['log_total_reviews'] * X['log_price']
    X['log_reviews_x_age'] = X['log_total_reviews'] * np.log1p(np.maximum(0, X['age_days']))
    
    X['peak_ccu'] = df['peak_ccu']
    X['log_peak_ccu'] = np.log1p(df['peak_ccu'])
    X['has_ccu'] = (df['peak_ccu'] > 0).astype(int)
    
    X['avg_playtime'] = df['avg_playtime_minutes']
    X['log_playtime'] = np.log1p(df['avg_playtime_minutes'])
    X['has_playtime'] = (df['avg_playtime_minutes'] > 0).astype(int)
    
    X['metacritic'] = df['metacritic_score']
    X['has_metacritic'] = (df['metacritic_score'] > 0).astype(int)
    
    X['dlc_count'] = df['dlc_count']
    X['log_dlc'] = np.log1p(df['dlc_count'])
    X['achievements'] = df['achievements']
    X['log_achievements'] = np.log1p(df['achievements'])
    X['n_languages'] = df['n_languages']
    X['log_languages'] = np.log1p(df['n_languages'])
    X['required_age'] = df['required_age']
    
    plats = df['platforms'].fillna('')
    X['has_mac'] = plats.str.contains('M').astype(int)
    X['has_linux'] = plats.str.contains('L').astype(int)
    X['n_platforms'] = plats.str.len()
    
    genres = df['genres'].fillna('')
    X['genre_f2p'] = genres.str.contains('Free to Play', case=False).astype(int)
    X['genre_indie'] = genres.str.contains('Indie', case=False).astype(int)
    X['genre_action'] = genres.str.contains('Action', case=False).astype(int)
    X['genre_casual'] = genres.str.contains('Casual', case=False).astype(int)
    X['genre_early_access'] = genres.str.contains('Early Access', case=False).astype(int)
    X['genre_mmo'] = genres.str.contains('Massively Multiplayer', case=False).astype(int)
    X['genre_rpg'] = genres.str.contains('RPG', case=False).astype(int)
    X['genre_strategy'] = genres.str.contains('Strategy', case=False).astype(int)
    X['genre_sim'] = genres.str.contains('Simulation', case=False).astype(int)
    
    X['self_published'] = (df['developers'].fillna('') == df['publishers'].fillna('')).astype(int)
    X['has_tags'] = df['top_tags'].notna().astype(int)
    
    return X

X_train = featurize(train)
y_train = train['success'].values
X_test = featurize(test)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

models = {
    'LogReg_L2': make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)),
    'LogReg_L1': make_pipeline(StandardScaler(), LogisticRegression(C=0.3, penalty='l1', solver='liblinear', max_iter=1000)),
    'RF': RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=3, random_state=42),
    'ET': ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=3, random_state=42),
    'GB': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    'HGB': HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05, min_samples_leaf=10, random_state=42),
}

oof_preds = {}
test_preds = {}

for name, model in models.items():
    oof = cross_val_predict(model, X_train, y_train, cv=skf, method='predict_proba')[:, 1]
    oof_preds[name] = oof
    auc = roc_auc_score(y_train, oof)
    # Find best threshold for F1
    best_f1, best_th = 0, 0.5
    for th in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(y_train, (oof >= th).astype(int))
        if f1 > best_f1:
            best_f1, best_th = f1, th
    print(f"{name:12s} | AUC: {auc:.4f} | Best F1: {best_f1:.4f} @ th={best_th:.2f} | F1@0.5: {f1_score(y_train, (oof>=0.5).astype(int)):.4f}")
    model.fit(X_train, y_train)
    test_preds[name] = model.predict_proba(X_test)[:, 1]

# Blend
blend_oof = np.mean([oof_preds[k] for k in ['LogReg_L2', 'RF', 'GB', 'HGB']], axis=0)
best_f1, best_th = 0, 0.5
for th in np.linspace(0.1, 0.9, 81):
    f1 = f1_score(y_train, (blend_oof >= th).astype(int))
    if f1 > best_f1:
        best_f1, best_th = f1, th
print(f"\nBLEND        | AUC: {roc_auc_score(y_train, blend_oof):.4f} | Best F1: {best_f1:.4f} @ th={best_th:.2f}")


Code output
LogReg_L2    | AUC: 0.9198 | Best F1: 0.7156 @ th=0.65 | F1@0.5: 0.6964
LogReg_L1    | AUC: 0.9226 | Best F1: 0.7402 @ th=0.34 | F1@0.5: 0.7143
RF           | AUC: 0.9555 | Best F1: 0.7636 @ th=0.51 | F1@0.5: 0.7500
ET           | AUC: 0.9475 | Best F1: 0.7538 @ th=0.31 | F1@0.5: 0.7339
GB           | AUC: 0.9397 | Best F1: 0.7460 @ th=0.24 | F1@0.5: 0.7368
HGB          | AUC: 0.9279 | Best F1: 0.7611 @ th=0.50 | F1@0.5: 0.7611

BLEND        | AUC: 0.9490 | Best F1: 0.7563 @ th=0.36


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_1.csv')

# Check if xgboost or lightgbm is installed
for pkg in ['xgboost', 'lightgbm', 'catboost']:
    try:
        __import__(pkg)
        print(pkg, "is installed")
    except ImportError:
        print(pkg, "NOT installed")

def featurize(df):
    X = pd.DataFrame(index=df.index)
    X['appid'] = df['appid']
    X['log_appid'] = np.log1p(df['appid'])
    dt = pd.to_datetime(df['release_date'], errors='coerce')
    ref_date = pd.Timestamp('2025-03-01')
    X['age_days'] = (ref_date - dt).dt.days.fillna(1000)
    X['release_year'] = dt.dt.year.fillna(2020)
    X['price_usd'] = df['price_usd']
    X['log_price'] = np.log1p(df['price_usd'])
    X['is_free'] = (df['price_usd'] == 0).astype(int)
    X['reviews_pos'] = df['reviews_positive']
    X['reviews_neg'] = df['reviews_negative']
    X['total_reviews'] = df['reviews_positive'] + df['reviews_negative']
    X['log_total_reviews'] = np.log1p(X['total_reviews'])
    X['pos_ratio'] = np.where(X['total_reviews'] > 0, df['reviews_positive'] / X['total_reviews'], 0.5)
    X['recommendations'] = df['recommendations']
    X['log_rec'] = np.log1p(df['recommendations'])
    X['has_rec'] = (df['recommendations'] > 0).astype(int)
    X['rev_minus_rec'] = np.maximum(0, X['total_reviews'] - df['recommendations'])
    X['log_rev_minus_rec'] = np.log1p(X['rev_minus_rec'])
    X['rec_to_rev_ratio'] = np.where(X['total_reviews'] > 0, df['recommendations'] / X['total_reviews'], 0)
    X['high_rev_no_rec'] = ((X['total_reviews'] >= 100) & (df['recommendations'] == 0)).astype(int)
    X['peak_ccu'] = df['peak_ccu']
    X['log_peak_ccu'] = np.log1p(df['peak_ccu'])
    X['avg_playtime'] = df['avg_playtime_minutes']
    X['log_playtime'] = np.log1p(df['avg_playtime_minutes'])
    X['has_playtime'] = (df['avg_playtime_minutes'] > 0).astype(int)
    X['metacritic'] = df['metacritic_score']
    X['has_metacritic'] = (df['metacritic_score'] > 0).astype(int)
    X['dlc_count'] = df['dlc_count']
    X['achievements'] = df['achievements']
    X['n_languages'] = df['n_languages']
    X['genre_f2p'] = df['genres'].fillna('').str.contains('Free to Play', case=False).astype(int)
    X['self_published'] = (df['developers'].fillna('') == df['publishers'].fillna('')).astype(int)
    return X

X_train = featurize(train)
y_train = train['success'].values
X_test = featurize(test)

rf = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=3, random_state=42)
gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
hgb = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05, min_samples_leaf=10, random_state=42)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, penalty='l1', solver='liblinear', max_iter=1000))

rf.fit(X_train, y_train)
gb.fit(X_train, y_train)
hgb.fit(X_train, y_train)
lr.fit(X_train, y_train)

res = test[['appid', 'name', 'release_date', 'price_usd', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score']].copy()
res['total_reviews'] = res['reviews_positive'] + res['reviews_negative']
res['p_rf'] = rf.predict_proba(X_test)[:, 1]
res['p_gb'] = gb.predict_proba(X_test)[:, 1]
res['p_hgb'] = hgb.predict_proba(X_test)[:, 1]
res['p_lr'] = lr.predict_proba(X_test)[:, 1]
res['p_mean'] = (res['p_rf'] + res['p_gb'] + res['p_hgb'] + res['p_lr']) / 4

pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 250)
print(res.sort_values('p_mean', ascending=False).head(40).to_string())


Code output
xgboost NOT installed
lightgbm NOT installed
catboost NOT installed
      appid                                                         name release_date  price_usd  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  total_reviews      p_rf      p_gb     p_hgb      p_lr    p_mean
20   790710                                           World of Warplanes   2022-02-10       0.00              3574              1400                0       130                 39250                69           4974  0.924592  0.996093  0.985314  0.997564  0.975891
11   582010                                        Monster Hunter: World   2018-08-08      29.99            427283             58615           296655     35233                  8934                88         485898  0.961037  0.923802  0.984228  0.999974  0.967260
5    327640                                                     CaesarIA   2015-01-20       0.00               834               599                0         4                   157                 0           1433  0.930064  0.964538  0.986249  0.926937  0.951947
61  1592190                                                      BONELAB   2022-09-29      39.99             12368              3368            14582       160                   793                 0          15736  0.923454  0.964951  0.957577  0.952732  0.949678
4    325210                                                      Arctico   2022-02-15       9.99              1499               582             1792        16                   160                 0           2081  0.963929  0.986051  0.979580  0.856538  0.946524
0    218060  BIT.TRIP Presents... Runner2: Future Legend of Rhythm Alien   2013-02-26      14.99              2798               248             1606         3                   555                 0           3046  0.937700  0.961646  0.990049  0.856972  0.936592
3    313780                                                     Conarium   2017-06-06      19.99              1644               484             1786         2                   204                71           2128  0.894567  0.959058  0.973746  0.854729  0.920525
7    399670                                                 Game Corp DX   2015-10-02       0.74              2702               373             2709         2                     0                 0           3075  0.905396  0.972383  0.964722  0.762769  0.901318
1    227000                                                    Primordia   2012-12-05       9.99              3159               105             2814         1                   244                 0           3264  0.876063  0.902956  0.980504  0.754261  0.878446
9    492630                                   Bear With Me - Episode One   2016-08-08       0.00               856               122              478         0                   128                 0            978  0.808276  0.869738  0.940343  0.791854  0.852553
29   964040                                                        Snood   2018-12-25       0.00               229                61                0        13                     0                 0            290  0.589210  0.884127  0.622496  0.821422  0.729314
52  1365760                                                       Defold   2021-01-28       0.00               153                24                0        13                     0                 0            177  0.443776  0.591868  0.688182  0.767716  0.622885
81  2403340                                                         大科学家   2025-01-12       0.00               147                 9                0         9                     0                 0            156  0.429283  0.903612  0.411664  0.708140  0.613175
16   702700                                            Super Bomberman R   2018-06-12      39.99               353               275              415         5                     0                 0            628  0.646222  0.740765  0.601710  0.323681  0.578094
51  1345470                                             Lockheart Indigo   2020-07-31       0.00               127                 2                0         0                     0                 0            129  0.330414  0.263028  0.418728  0.448673  0.365211
2    262980                                                       C-RUSH   2014-02-17       1.99                24                82                0         0                     0                 0            106  0.396365  0.172193  0.392476  0.382467  0.335875
10   527420                                   Demon Hunter 3: Revelation   2016-12-01       1.49               259                30              189         4                     0                 0            289  0.313583  0.187381  0.234493  0.464504  0.299990
45  1226640                                           Pieces of my Heart   2020-12-21       9.99               313                64              377         1                     0                 0            377  0.284528  0.278944  0.596510  0.038704  0.299671
59  1525560                                          A Knights Adventure   2021-02-05       0.00                 6                 0                0         0                     0                 0              6  0.250291  0.206205  0.157899  0.037455  0.162962
8    467090                                            A Game of Changes   2016-06-02       0.99               124                58              108         0                   130                 0            182  0.119900  0.072375  0.090612  0.355646  0.159633
23   805500                                   Dokkaebi Hentai Adventures   2018-02-28       0.99                59                42                0         0                     0                 0            101  0.197963  0.058615  0.053554  0.326142  0.159069
82  2421800                                            Lewd Puzzle [18+]   2023-06-17       9.99                74                25                0         0                   274                 0             99  0.229489  0.109246  0.073142  0.085089  0.124242
12   629030                                    Employee Recycling Center   2017-05-15       3.99                40               100              128         0                   297                 0            140  0.100380  0.038356  0.124910  0.159264  0.105727
34  1113780                                  Uncharted Tides: Port Royal   2019-08-29       3.74               163                32              125         1                     0                 0            195  0.030850  0.011538  0.034819  0.264912  0.085530
14   675240                                        Shining Song Starnova   2018-09-13       7.49               313                18              309         0                     0                 0            331  0.136471  0.025712  0.029469  0.137584  0.082309
98  3245900                                                 POKER BATTLE   2024-10-13       1.99                 0                 2                0         0                     0                 0              2  0.081814  0.136372  0.088008  0.018842  0.081259
26   877940                                                     Gekraxel   2019-08-30       0.00                19                 2                0         0                     0                 0             21  0.104670  0.061023  0.018475  0.071563  0.063933
73  2254860                      Inexplicable Geeks #RestoreTheMillerCut   2023-07-20       0.99                 0                 1                0         0                     0                 0              1  0.061603  0.078122  0.067220  0.016624  0.055892
40  1202360                                         VR Gigapixel Gallery   2020-07-01       0.00                 7                 1                0         0                     0                 0              8  0.059743  0.015152  0.085326  0.046255  0.051619
86  2638100                                                  Fresh Story   2023-11-07       8.29               122                30              152        10                     0                 0            152  0.044278  0.014991  0.077438  0.062298  0.049752
97  3191720                                           Sea Of Radiation 2   2024-11-29       5.99                61                 5                0         5                     0                 0             66  0.039874  0.012630  0.023029  0.098299  0.043458
17   705100                                            Marshmallow Melee   2017-10-06      14.99                68                14                0         1                     8                 0             82  0.041261  0.010458  0.020972  0.071660  0.036088
24   827420                                                  Coin Pusher   2019-02-13       0.55                43                36                0         0                     0                 0             79  0.006983  0.011133  0.007488  0.093061  0.029667
99  3324640                                             The Grave Keeper   2024-11-24       0.99                 1                 2                0         1                     0                 0              3  0.044785  0.012511  0.028398  0.026477  0.028043
28   909830                                 Color by Number - Pixel Draw   2018-08-22       1.99                15                 7                0         1                     0                 0             22  0.025320  0.010678  0.012716  0.056676  0.026348
83  2489370                                        Internet Cafe Creator   2023-08-29       5.99                60                26                0         0                     0                 0             86  0.024669  0.010383  0.008637  0.061628  0.026329
84  2511050                              Brazen Blaze -3vs3 Brawl Arena-   2024-07-18      14.99                64                13                0         1                     0                 0             77  0.020539  0.009414  0.017795  0.052302  0.025012
6    388680                              Unfinished - An Artist's Lament   2015-08-04       4.99                23                11                0         0                     0                 0             34  0.019024  0.008924  0.014783  0.048576  0.022827
56  1458590                                        Anime Artist 3: Harem   2020-11-19       1.99                60                10                0         0                     0                 0             70  0.008145  0.009595  0.008347  0.064718  0.022701
50  1309780                                          MODERN NAVAL COMBAT   2022-12-01      19.99                45                29                0         0                     0                 0             74  0.021497  0.009220  0.021328  0.038144  0.022547


Python
import pandas as pd

test = pd.read_csv('test_batch_1.csv')
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
test['release_year'] = pd.to_datetime(test['release_date']).dt.year

mask = (
    (test['total_reviews'] >= 30) |
    (test['price_usd'] == 0) |
    (test['peak_ccu'] > 0) |
    (test['avg_playtime_minutes'] > 0) |
    (test['release_year'] <= 2017) |
    (test['recommendations'] > 0) |
    (test['metacritic_score'] > 0) |
    (test['dlc_count'] > 0)
)
cands = test[mask].sort_values('total_reviews', ascending=False)
print(f"Total candidates: {len(cands)}")
cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'dlc_count']
print(cands[cols].to_string())


Code output
Total candidates: 54
      appid                                                         name release_date  price_usd  total_reviews  recommendations  peak_ccu  avg_playtime_minutes  dlc_count
11   582010                                        Monster Hunter: World   2018-08-08      29.99         485898           296655     35233                  8934        200
61  1592190                                                      BONELAB   2022-09-29      39.99          15736            14582       160                   793          1
20   790710                                           World of Warplanes   2022-02-10       0.00           4974                0       130                 39250         12
1    227000                                                    Primordia   2012-12-05       9.99           3264             2814         1                   244          2
7    399670                                                 Game Corp DX   2015-10-02       0.74           3075             2709         2                     0          1
0    218060  BIT.TRIP Presents... Runner2: Future Legend of Rhythm Alien   2013-02-26      14.99           3046             1606         3                   555          2
3    313780                                                     Conarium   2017-06-06      19.99           2128             1786         2                   204          1
4    325210                                                      Arctico   2022-02-15       9.99           2081             1792        16                   160          0
5    327640                                                     CaesarIA   2015-01-20       0.00           1433                0         4                   157          1
9    492630                                   Bear With Me - Episode One   2016-08-08       0.00            978              478         0                   128          1
16   702700                                            Super Bomberman R   2018-06-12      39.99            628              415         5                     0          0
45  1226640                                           Pieces of my Heart   2020-12-21       9.99            377              377         1                     0          1
14   675240                                        Shining Song Starnova   2018-09-13       7.49            331              309         0                     0          4
29   964040                                                        Snood   2018-12-25       0.00            290                0        13                     0          0
10   527420                                   Demon Hunter 3: Revelation   2016-12-01       1.49            289              189         4                     0          0
34  1113780                                  Uncharted Tides: Port Royal   2019-08-29       3.74            195              125         1                     0          0
8    467090                                            A Game of Changes   2016-06-02       0.99            182              108         0                   130          0
52  1365760                                                       Defold   2021-01-28       0.00            177                0        13                     0          0
81  2403340                                                         大科学家   2025-01-12       0.00            156                0         9                     0          0
86  2638100                                                  Fresh Story   2023-11-07       8.29            152              152        10                     0          0
12   629030                                    Employee Recycling Center   2017-05-15       3.99            140              128         0                   297          0
51  1345470                                             Lockheart Indigo   2020-07-31       0.00            129                0         0                     0          0
2    262980                                                       C-RUSH   2014-02-17       1.99            106                0         0                     0          0
23   805500                                   Dokkaebi Hentai Adventures   2018-02-28       0.99            101                0         0                     0          1
82  2421800                                            Lewd Puzzle [18+]   2023-06-17       9.99             99                0         0                   274          0
83  2489370                                        Internet Cafe Creator   2023-08-29       5.99             86                0         0                     0          0
17   705100                                            Marshmallow Melee   2017-10-06      14.99             82                0         1                     8          0
24   827420                                                  Coin Pusher   2019-02-13       0.55             79                0         0                     0          0
84  2511050                              Brazen Blaze -3vs3 Brawl Arena-   2024-07-18      14.99             77                0         1                     0          0
50  1309780                                          MODERN NAVAL COMBAT   2022-12-01      19.99             74                0         0                     0          0
56  1458590                                        Anime Artist 3: Harem   2020-11-19       1.99             70                0         0                     0          3
97  3191720                                           Sea Of Radiation 2   2024-11-29       5.99             66                0         5                     0          0
47  1245500                                                Break the Web   2020-03-24       1.99             60                0         0                     0          0
46  1239490                      LOVE - A Puzzle Box Filled with Stories   2020-10-21       9.99             54                0         0                     0          0
58  1523670                                                         Eggy   2021-07-20       4.99             44                0         0                     0          0
22   801870                                                        Ramen   2018-03-30       7.99             43                0         0                     0          0
36  1175060                                              Human Simulator   2020-01-12       9.99             40                0         1                     0          0
54  1407080                                                 Fisti-Fluffs   2021-09-23      19.99             38                0         0                     0          0
75  2266780                                                    Ascendant   2025-01-31       9.99             37                0         2                     0          0
80  2326050                                                    Dethroned   2024-05-26      19.99             37                0         0                     0          0
19   752050                                        Virtual Reality Girls   2017-11-25      11.99             35                0         0                     0          0
6    388680                              Unfinished - An Artist's Lament   2015-08-04       4.99             34                0         0                     0          0
44  1222540                               Gastova: The Witches of Arkana   2022-12-06      14.99             30                0         0                     0          1
28   909830                                 Color by Number - Pixel Draw   2018-08-22       1.99             22                0         1                     0          6
26   877940                                                     Gekraxel   2019-08-30       0.00             21                0         0                     0          0
27   899990                                                LVN Fake News   2018-08-21       2.49             19                0         0                     0          2
96  3169660                                               Looney Landers   2025-02-05       7.99             16                0         1                     0          1
70  2213450                                                  Hell Runner   2022-12-08       5.99             15                0         0                     0          1
40  1202360                                         VR Gigapixel Gallery   2020-07-01       0.00              8                0         0                     0          0
18   722600                                      The Last Monster Master   2017-09-28       6.99              8                0         0                     0          0
13   673870                                        Math Combat Challenge   2017-11-03       5.99              6                0         0                     0          0
59  1525560                                          A Knights Adventure   2021-02-05       0.00              6                0         0                     0          0
15   693310                                                        Bomsy   2017-11-02       3.99              6                0         0                     0          0
99  3324640                                             The Grave Keeper   2024-11-24       0.99              3                0         1                     0          0


Code snippet
appid,success_pred
218060,1
227000,1
262980,0
313780,1
325210,1
327640,1
388680,0
399670,1
467090,0
492630,1
527420,0
582010,1
629030,1
673870,0
675240,0
693310,0
702700,0
705100,0
722600,0
752050,0
790710,1
796920,0
801870,0
805500,0
827420,0
873330,0
877940,0
899990,0
909830,0
964040,1
973260,0
1002900,0
1012390,0
1022610,0
1113780,0
1131680,0
1175060,0
1188460,0
1200430,0
1202120,0
1202360,0
1211070,0
1215650,0
1216150,0
1222540,0
1226640,0
1239490,0
1245500,0
1265460,0
1308270,0
1309780,0
1345470,1
1365760,1
1398110,0
1407080,0
1454650,0
1458590,0
1474550,0
1523670,0
1525560,0
1533410,0
1592190,1
1652940,0
1783910,0
1878670,0
1906150,0
1907280,0
1928330,0
2014240,0
2135890,0
2213450,0
2224400,0
2243660,0
2254860,0
2259070,0
2266780,0
2298990,0
2303500,0
2307760,0
2322530,0
2326050,0
2403340,1
2421800,0
2489370,0
2511050,0
2598110,0
2638100,0
2646350,0
2700550,0
2757400,0
2844320,0
2850410,0
2883650,0
2928270,0
3030620,0
3138640,0
3169660,0
3191720,0
3245900,0
3324640,0





Neon
High

```

## Gemini's response

Hide code (code run in the follow-up turn)
Gemini said
Python
import pandas as pd

test = pd.read_csv('test_batch_1.csv')
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

pred_ones = [218060, 227000, 313780, 325210, 327640, 399670, 492630, 582010, 629030, 790710, 964040, 1345470, 1365760, 1592190, 2403340]
test['pred'] = test['appid'].isin(pred_ones).astype(int)

print("Total predicted 1s:", test['pred'].sum())
cols = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'genres', 'pred']
print("\n=== PREDICTED 1s ===")
print(test[test['pred'] == 1][cols].sort_values('total_reviews', ascending=False).to_string())

print("\n=== HIGHEST-REVIEW PREDICTED 0s ===")
print(test[test['pred'] == 0][cols].sort_values('total_reviews', ascending=False).head(15).to_string())


Code output
Total predicted 1s: 15

=== PREDICTED 1s === (and HIGHEST-REVIEW PREDICTED 0s); printed tables of the 15 predicted positives and the top-15 highest-review predicted negatives (omitted here for brevity; matches the appids discussed below).

Predictions for test_batch_1.csv were produced using a Python (pandas, numpy, scikit-learn) pipeline combining exploratory analysis of train_examples.csv, feature engineering, 10-fold stratified cross-validation across multiple classifiers, probability averaging, and targeted heuristic review on borderline titles.

1. Code Executed & Pipeline Steps

Data Inspection & EDA: Loaded train_examples.csv (400 rows: 60 positive / 15.0%, 340 negative / 85.0%; release dates 2012-03-16 to 2025-02-28) and test_batch_1.csv (100 rows; release dates 2012-12-05 to 2025-02-05). Computed class-conditional quantiles and cross-tabs across review volume, recommendations, playtime, concurrent users, and pricing.

Error/Edge-Case Inspection: Printed every success = 1 training game with < 1,000 total reviews and every success = 0 training game with total_reviews >= 100, avg_playtime_minutes > 0, or peak_ccu >= 5 to isolate what separates true hits from near-misses in the ambiguous middle band (100–1,500 reviews).

Feature Engineering: Built a numeric feature matrix capturing SteamSpy's underlying owner-estimation mechanics:

- Review volume & sentiment: total_reviews = reviews_positive + reviews_negative, log(1+total_reviews), pos_ratio = reviews_positive / total_reviews.
- Store vs. non-store acquisition gap: recommendations, has_rec = I(recommendations > 0), rev_minus_rec = max(0, total_reviews − recommendations), recommendations/total_reviews, and high_rev_no_rec = I(total_reviews ≥ 100 ∧ recommendations = 0). Because Steam's recommendations field tracks direct Steam-store purchases while total reviews include keys, bundles, giveaways, and Free-to-Play downloads, a large gap signals high owner-to-review multipliers.
- Pricing & monetization: price_usd, log(1+price_usd), is_free = I(price_usd = 0), and a Free to Play genre indicator.
- Age & catalog era: appid, log(1+appid), release_year, and age_days relative to 2025-03-01. Older games accumulate more bundle/sale owners per review.
- Activity & metadata: log(1+peak_ccu), log(1+avg_playtime_minutes), I(avg_playtime_minutes > 0), metacritic_score, dlc_count, achievements, n_languages, and self_published = I(developers = publishers).

10-Fold Stratified Cross-Validation & Ensembling: Evaluated six scikit-learn models using out-of-fold probabilities and swept decision thresholds τ ∈ [0.10, 0.90] to maximize positive-class F1. Then fit the top four diverse models (RandomForest, GradientBoosting, HistGradientBoosting, and LogReg_L1) on all 400 training rows and averaged their test-set probabilities into p_mean.

| Model | 10-Fold ROC-AUC | F1 at τ=0.50 | Best CV F1 | Optimal τ |
|---|---|---|---|---|
| RandomForest (max_depth=6, min_samples_leaf=3) | 0.9555 | 0.7500 | 0.7636 | 0.51 |
| HistGradientBoosting (max_depth=3, min_samples_leaf=10) | 0.9279 | 0.7611 | 0.7611 | 0.50 |
| ExtraTrees (max_depth=8, min_samples_leaf=3) | 0.9475 | 0.7339 | 0.7538 | 0.31 |
| GradientBoosting (max_depth=3, lr=0.05) | 0.9397 | 0.7368 | 0.7460 | 0.24 |
| LogisticRegression (L1, C=0.3) | 0.9226 | 0.7143 | 0.7402 | 0.34 |
| LogisticRegression (L2, C=0.5) | 0.9198 | 0.6964 | 0.7156 | 0.65 |
| 4-Model Blend (RF, GB, HGB, LogReg_L2) | 0.9490 | — | 0.7563 | 0.36 |

2. Key Patterns & Thresholds Found in train_examples.csv

Total reviews is the primary separator, but the cutoff depends heavily on price and age:
- success = 0: median = 14 reviews, 75th percentile = 44, 90th percentile = 160.7, max = 1,544.
- success = 1: median = 873.5 reviews, 25th percentile = 349.5, 10th percentile = 99.0.
- The simple threshold total_reviews ≥ 100 captured 54/60 (90.0%) of positives while excluding 292/340 (85.9%) of negatives.
- Above ~1,550 total reviews, every single game in train_examples.csv was success = 1 (24/24).
- Free games (price_usd == 0) clear 50,000 owners with far fewer reviews: Free-to-Play users review at a much lower rate than paying buyers. In training, free games with 250–890 reviews and recommendations == 0 were consistently success = 1 (e.g., Knights of Pen and Paper 2: Free Edition at 252 reviews, Sopwith VR at 339, SWARMRIDERS at 486, Hellpoint: The Thespian Feast at 765).
- Non-zero avg_playtime_minutes is a strong secondary signal: Because SteamSpy only computes non-zero average playtime when enough sampled profiles own and play the title, avg_playtime_minutes > 0 occurred in 30/60 (50.0%) of positives vs. only 16/340 (4.7%) of negatives.
- Expensive or recent paid games have much lower owner-to-review ratios: High-priced ($15–$40) or recently released (2022–2025) paid games often failed to reach 50,000 owners even with 600–1,500 reviews—for example, AEW: Fight Forever ($39.99, 1,544 reviews, 0 playtime → 0), Moonscars ($19.99, 1,157 reviews → 0), Priest Simulator: Vampire Show ($19.99, 810 reviews → 0), and Heart of the Machine ($29.99, 2025, 678 reviews → 0).
- Base-rate calibration for F1: With a ~15% positive rate in the full dataset and CV optimal blend thresholds around τ ≈ 0.36, selecting ~15 positives in the 100-game test batch balanced precision and recall.

3. Decision Logic & Example Walkthroughs

The final 15 positive predictions break down into three tiers, plus two manual heuristic overrides where domain patterns conflicted with the raw ensemble score.

Clear Positives (success_pred = 1, 10 games, all p_mean >= 0.85)
Every game in this group had either massive review counts (> 1,400), strong historical/bundle exposure, or F2P scale plus recorded playtime:
- 582010 Monster Hunter: World (p_mean = 0.967): 485,898 reviews, 35,233 peak CCU, 8,934 min avg playtime, Metacritic 88. Unambiguous blockbuster.
- 1592190 BONELAB (p_mean = 0.950): 15,736 reviews, 160 peak CCU, 793 min avg playtime. Far above the paid-game threshold.
- 790710 World of Warplanes (p_mean = 0.976): $0.00, 4,974 reviews, 130 peak CCU, 39,250 min avg playtime. Classic high-owner F2P MMO.
- 218060 BIT.TRIP Presents... Runner2 (3,046 reviews, 555 min playtime, 2013), 227000 Primordia (3,264 reviews, 244 min playtime, 2012), 399670 Game Corp DX (3,075 reviews, $0.74, 2015), 313780 Conarium (2,128 reviews, 204 min playtime, Metacritic 71), 325210 Arctico (2,081 reviews, 16 CCU, 160 min playtime), 327640 CaesarIA ($0.00, 1,433 reviews, 157 min playtime), and 492630 Bear With Me - Episode One ($0.00, 978 reviews, 128 min playtime).

Borderline Free-to-Play Positives (success_pred = 1, 4 games, p_mean = 0.365–0.729)
All four are $0.00 titles with recommendations = 0 and 129–290 reviews—the exact profile where F2P owner-to-review ratios push SteamSpy estimates over 50,000:
- 964040 Snood (p_mean = 0.729): $0.00, 290 reviews, 13 peak CCU, released 2018.
- 1365760 Defold (p_mean = 0.623): $0.00, 177 reviews, 13 peak CCU, widely distributed free game engine on Steam.
- 2403340 大科学家 (p_mean = 0.613): $0.00, 156 reviews, 9 peak CCU despite launching only weeks before the snapshot (2025-01-12).
- 1345470 Lockheart Indigo (p_mean = 0.365): $0.00, 129 reviews, released 2020; cleared the optimal CV blend threshold (~0.36) due to being free and older.

Manual Heuristic Overrides (2 borderline calls)
Two predictions diverged from a strict p_mean cutoff based on training-set edge cases:
- 702700 Super Bomberman R → predicted 0 (despite p_mean = 0.578; tree models gave 0.60–0.74, while LogReg_L1 gave 0.324): Priced at $39.99 with 628 reviews, 415 recommendations, 5 peak CCU, and 0 recorded playtime. This closely mirrored expensive paid negatives in train_examples.csv (AEW: Fight Forever at $39.99 / 1,544 reviews / 0 playtime and Civil War II at $39.99 / 328 reviews / 0 playtime), so it was overridden to 0 to protect precision.
- 629030 Employee Recycling Center → predicted 1 (despite p_mean = 0.106): Released in 2017 at $3.99 with 140 reviews (mostly negative: 40 pos / 100 neg) and 297 minutes of average playtime. Cheap 2015–2017 indie titles with skewed negative reviews and non-zero multi-hour playtime often reflect Steam bundle/trading-card farming distributions that inflate SteamSpy owner counts (similar to Pester in training: 2015, $0.99, 118 reviews, 202 min playtime → 1). In hindsight, this was the riskiest positive call since the statistical ensemble scored it low and similar training games like Weird Hero (203 reviews, 142 min playtime) and The Temporal Invasion (108 reviews, 292 min playtime) were 0.

Typical Negatives (success_pred = 0, 85 games)
Negatives fell into two distinct buckets:
- Mid-review paid games below the 50k owner threshold: Games like 1226640 Pieces of my Heart ($9.99, 377 reviews, 0 playtime, p_mean = 0.300), 675240 Shining Song Starnova ($7.49, 331 reviews, 0 CCU, 0 playtime, p_mean = 0.082), 527420 Demon Hunter 3: Revelation ($1.49, 289 reviews, 0 playtime, p_mean = 0.300), and 2638100 Fresh Story ($8.29, 2023, 152 reviews, 0 playtime, p_mean = 0.050). For paid games at normal Steam review rates (~20–50 owners per review), 150–400 reviews typically corresponds to roughly 5,000–20,000 owners—well below 50,000.
- Low-review long-tail games: 76 of the 100 test games had < 100 total reviews (and 66 had < 50), almost all with recommendations = 0, peak_ccu = 0, and avg_playtime_minutes = 0 (e.g., 2489370 Internet Cafe Creator at 86 reviews, 2266780 Ascendant at 37 reviews, and 6 games with 0 reviews). Ensemble probabilities for this tail were almost uniformly < 0.05.
