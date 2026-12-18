# Gemini 4 Neon Direct LLM: Batch 3 reasoning

Chat URL: https://gemini.google.com/app/00572048d2335017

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
test = pd.read_csv('test_batch_3.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nTrain columns:", list(train.columns))
print("Test columns:", list(test.columns))
print("\nTrain target distribution:")
print(train['success'].value_counts(dropna=False))
print(train['success'].value_counts(normalize=True))
print("\nTrain head:")
print(train.head(5).to_string())
print("\nTrain info:")
print(train.info())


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


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

train['release_year'] = pd.to_datetime(train['release_date'], errors='coerce').dt.year
test['release_year'] = pd.to_datetime(test['release_date'], errors='coerce').dt.year

print("=== Train Summary by success ===")
num_cols = ['price_usd', 'required_age', 'dlc_count', 'achievements', 'n_languages',
            'reviews_positive', 'reviews_negative', 'total_reviews', 'recommendations',
            'metacritic_score', 'peak_ccu', 'avg_playtime_minutes', 'release_year', 'appid']

for col in num_cols:
    s0 = train[train['success'] == 0][col]
    s1 = train[train['success'] == 1][col]
    print(f"{col:22s} | s0 med={s0.median():8.1f}, p90={s0.quantile(0.9):8.1f}, max={s0.max():8.1f} | s1 min={s1.min():8.1f}, p10={s1.quantile(0.1):8.1f}, med={s1.median():8.1f}")

print("\n=== Check overlap around total_reviews ===")
print("Success=1 with lowest total_reviews (bottom 25):")
cols_show = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'achievements', 'metacritic_score', 'success']
print(train[train['success']==1].sort_values('total_reviews')[cols_show].head(25).to_string())

print("\nSuccess=0 with highest total_reviews (top 30):")
print(train[train['success']==0].sort_values('total_reviews', ascending=False)[cols_show].head(30).to_string())


Code output
=== Train Summary by success ===
price_usd              | s0 med=     5.0, p90=    15.0, max=    70.0 | s1 min=     0.0, p10=     0.0, med=     7.5
required_age           | s0 med=     0.0, p90=     0.0, max=    21.0 | s1 min=     0.0, p10=     0.0, med=     0.0
dlc_count              | s0 med=     0.0, p90=     1.0, max=    19.0 | s1 min=     0.0, p10=     0.0, med=     0.0
achievements           | s0 med=     3.5, p90=    37.1, max=  1596.0 | s1 min=     0.0, p10=     0.0, med=    15.5
n_languages            | s0 med=     1.0, p90=    10.0, max=   103.0 | s1 min=     1.0, p10=     1.0, med=     5.0
reviews_positive       | s0 med=    11.0, p90=   113.0, max=   962.0 | s1 min=     0.0, p10=    81.1, med=   656.5
reviews_negative       | s0 med=     3.0, p90=    29.2, max=   658.0 | s1 min=     0.0, p10=     9.6, med=   209.0
total_reviews          | s0 med=    14.0, p90=   160.7, max=  1544.0 | s1 min=     2.0, p10=    99.0, med=   873.5
recommendations        | s0 med=     0.0, p90=   122.1, max=  1158.0 | s1 min=     0.0, p10=     0.0, med=   609.5
metacritic_score       | s0 med=     0.0, p90=     0.0, max=    83.0 | s1 min=     0.0, p10=     0.0, med=     0.0
peak_ccu               | s0 med=     0.0, p90=     1.0, max=    70.0 | s1 min=     0.0, p10=     0.0, med=     4.0
avg_playtime_minutes   | s0 med=     0.0, p90=     0.0, max=  2415.0 | s1 min=     0.0, p10=     0.0, med=     3.5
release_year           | s0 med=  2021.0, p90=  2024.0, max=  2025.0 | s1 min=  2012.0, p10=  2013.9, med=  2018.0
appid                  | s0 med=1496645.0, p90=2856226.0, max=3486680.0 | s1 min= 39520.0, p10=245751.0, med=659910.0

=== Check overlap around total_reviews ===
Success=1 with lowest total_reviews (bottom 25):
       appid                                      name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  achievements  metacritic_score  success
91   1374590                               Monsterwolf   2020-08-11       0.99              2                 0                 2                0         0                     0             7                 0        1
145  2813290                               Spiderbro 2   2024-02-27       0.00              5                 4                 1                0         0                     0             0                 0        1
124  1150820                                   Delphyq   2021-10-19      14.99              7                 1                 6                0         0                     0             0                 0        1
208  2600790                                    SAMUZA   2024-01-09       0.00             18                18                 0                0         1                     0            25                 0        1
392  1361660                                Alas Astra   2021-12-26       0.00             34                24                10                0         0                     0             0                 0        1
108  1232100                                 BroodStar   2022-06-15      10.99             90                86                 4                0         0                     0            79                 0        1
300  1284080                               Legion Gold   2020-07-09       9.99            100                83                17                0         5                     0             0                 0        1
292   234510     Rising Storm Game of the Year Edition   2013-05-30       2.99            107               106                 1                0         0                     0             0                82        1
100   354920                                    Pester   2015-08-21       0.99            118                64                54                0         0                   202             0                 0        1
68    467310                Rogue Port - Red Nightmare   2016-05-09       4.99            133               104                29                0       106                   311            11                 0        1
298   369040                      Yargis - Space Melee   2015-06-30       2.99            226               135                91                0         0                     0             9                 0        1
147   208110                       Myst V: End of Ages   2012-03-16       9.99            243               156                87              221         3                     0             0                80        1
302   794820  Knights of Pen and Paper 2: Free Edition   2018-02-21       0.00            252               157                95                0         0                     0            33                 0        1
196   504920                           39 Days to Mars   2018-04-25      19.99            310               265                45              219         0                   339            23                71        1
326   998660                                Sopwith VR   2018-12-26       0.00            339               290                49                0         1                     0             0                 0        1
230  1978330                              Life Gallery   2023-01-12       2.99            353               292                61              311         1                     0            10                 0        1
233   304580         CITYCONOMY: Service for your City   2015-12-02       9.99            422               210               212              245         1                     0            25                 0        1
129   490230                               SWARMRIDERS   2016-06-15       0.00            486               431                55                0         1                     0             4                 0        1
316   306700                             Iron Fisticle   2014-09-16       8.99            488               410                78              334         0                     0            31                 0        1
14     39520                    The Guild Gold Edition   2014-09-09       9.99            540               398               142              494        12                   160             0                82        1
55   2423300                   迷宮校舎 | School Labyrinth   2024-02-21       6.99            674               561               113              614        16                   218             9                 0        1
295  1761780             Creepy Tale 3: Ingrid Penance   2023-03-09       4.99            707               657                50              605        11                   670            33                 0        1
320   324260                               VoidExpanse   2015-04-02      14.99            745               531               214              557         3                  1684            35                59        1
261  1243140             Hellpoint: The Thespian Feast   2020-02-20       0.00            765               535               230                0         0                     0             0                 0        1
77   1010860                             Hide and Seek   2019-02-01       0.99            768               473               295              570         0                     0             0                 0        1

Success=0 with highest total_reviews (top 30):
       appid                                   name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  achievements  metacritic_score  success
54   1913210                     AEW: Fight Forever   2023-06-29      39.99           1544               886               658             1158        10                     0            38                 0        0
136  1374970                              Moonscars   2022-09-27      19.99           1157               962               195              917         3                   285            34                 0        0
399   664180                        Draw Puzzle 画之谜   2017-08-04       4.99            908               885                23              759         1                     0           272                 0        0
391   206370  Tales From Space: Mutant Blobs Attack   2012-08-15       2.49            891               815                76              516        11                     7            14                83        0
329   950620         Priest Simulator: Vampire Show   2024-12-05      19.99            810               776                34              665         2                     0            26                 0        0
72   2001070                   Heart of the Machine   2025-01-31      29.99            678               631                47              640        70                  1279           145                 0        0
238   883100                     360 No Scope Arena   2018-09-06       0.99            637               569                68              446         0                     2             0                 0        0
148  1585020                               JUNKPUNK   2021-11-12      15.99            592               435               157              548         6                  2415             0                 0        0
29   2552310                            Dungeon Inn   2024-11-13      12.99            469               442                27              403         0                     0             0                 0        0
350   975950                                  Effie   2020-01-28      19.99            448               336               112              103         2                     0            26                70        0
53   1174400            Togainu no Chi ~Lost Blood~   2020-02-25       9.99            404               390                14              382        17                     0            16                 0        0
5     300260                     Planetoid Pioneers   2018-02-08      19.99            388               243               145              351         0                     0             1                 0        0
209   355860              Albino Lullaby: Episode 1   2015-09-14      14.99            376               264               112              251         0                     0            28                 0        0
353   761350           Booth: A Dystopian Adventure   2020-07-22       9.99            359               327                32              316         0                     0            24                 0        0
74    306630                           Civil War II   2014-07-03      39.99            328               257                71              276        19                     0             0                 0        0
322  1161160                       Talesshop Puzzle   2019-10-06       0.00            326               305                21                0         0                     0             7                 0        0
253   415950                        Yohjo Simulator   2015-11-17       4.99            270               144               126              238         0                     0             0                 0        0
183  1426280                      Hello Puppets! VR   2020-10-22      19.99            261               216                45              183         0                     0             0                 0        0
191   369830                             Toonstruck   2016-11-15       9.99            254               246                 8              238         0                     0             0                 0        0
126   374400                               VoiceBot   2015-06-04      19.99            248               160                88              173         0                    14             0                 0        0
22    427570                      Dawn of Andromeda   2017-05-04      29.99            239               105               134              187         0                     0            34                70        0
303  2004440                            Pocket City   2022-08-21       2.99            238               224                14              227         1                   289             0                 0        0
265  2377420                          Eris Dysnomia   2023-08-18      12.99            231               213                18              201         4                     0             0                 0        0
340  2276420                         Songs Of Death   2024-07-30       6.99            211               184                27              144         2                     0            20                 0        0
205   543980              Zombie Exodus: Safe Haven   2016-10-28       7.99            210               181                29              205         8                     0            41                 0        0
348   490870                             Weird Hero   2016-11-18       3.99            203               140                63              173         0                   142            15                 0        0
304   887970                     Generation Streets   2020-02-10       0.00            202               151                51                0         0                     0             4                 0        0
341  1646350                                   夏恋幻梦   2022-08-18       4.99            193               180                13                0         2                     0            26                 0        0
366  1520840        Ms. Han's After-School Tutoring   2021-08-19       0.00            192                83               109              142         2                     0             0                 0        0
88    691080                       3D Hardcore Cube   2017-08-22       2.99            191               106                85              150         0                     0          1596                 0        0


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

print("=== Test batch 3 summary (sorted by total_reviews descending) ===")
cols_show = ['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'achievements', 'metacritic_score', 'n_languages', 'dlc_count']
print(test.sort_values('total_reviews', ascending=False)[cols_show].head(45).to_string())
print("\n=== Rest of test batch 3 (total_reviews <= 45th) ===")
print(test.sort_values('total_reviews', ascending=False)[cols_show].iloc[45:].to_string())


Code output
=== Test batch 3 summary (sorted by total_reviews descending) ===
      appid                                  name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  achievements  metacritic_score  n_languages  dlc_count
15   680420                             OUTRIDERS   2021-04-01      19.99          60306             40096             20210            45391       211                  3530            52                 0           13          2
17   688130     Pogostuck: Rage With Your Friends   2019-02-28       6.99           6042              5052               990             5234        77                     0            68                 0           15          0
33  1161590            Punch Club 2: Fast Forward   2023-07-20      19.99           3636              3024               612             3023        51                   906            66                 0           11          3
4    327090                          Out of Reach   2018-07-13      14.99           3038              1743              1295             2378         2                     0            44                 0           14          0
80  2311190                    Garten of Banban 3   2023-05-05       4.99           2643              1921               722             2366        24                   404             0                 0           15          0
6    342940                       Project: Gorgon   2018-03-12      19.99           2348              2002               346             2112       126                     0             0                 0            1          2
87  2654470                          BUNNY GARDEN   2024-04-18      17.49            988               909                79              986        43                   120            23                 0            4          0
41  1299320           Midnight Castle Succubus DX   2020-09-18      12.99            984               925                59              983         3                   638            37                 0            4          1
83  2429350                             myPOPGOES   2024-08-01       4.99            695               595               100              663         1                     0            21                 0            2          0
0    250030                 Lilly Looking Through   2013-11-01       9.99            694               520               174              188         0                     0             0                71           12          0
77  2257010                     Creeper World IXE   2024-12-12      19.99            644               453               191              619        73                     0            28                 0            1          1
8    457420  Surgeon Simulator VR: Meet The Medic   2016-04-05       0.00            533               406               127                0         1                     0             0                 0            1          0
5    330990  Demon Hunter: Chronicles from Beyond   2014-12-04      14.99            529               338               191              286         5                   158            28                 0           11          0
50  1493300                     100 hidden aliens   2020-12-19       1.99            476               403                73              420         0                     0           100                 0            1          0
40  1293730                         Broken Pieces   2022-09-09      24.99            432               318               114              323         2                     0            14                 0           11          0
38  1249060                          MyCompany996   2020-10-22       9.99            375               269               106              302         0                   477           113                 0            2          0
28   937850                   Hidden Paws Mystery   2018-12-18       4.99            282               265                17              250         0                     0            15                 0           15          0
21   788420                      Potion Explosion   2018-05-16       6.99            251               212                39              111         1                     0             0                 0            9          1
3    324070                                    iO   2014-12-05       4.99            231               187                44              102         0                   297            39                 0            8          0
37  1238520                 Dandelions in the Sky   2020-07-21       3.99            218               195                23              156         0                     0            11                 0            2          2
43  1339260                                  末代侠客   2021-06-11       3.99            217               188                29              192         1                     0            39                 0            1          0
66  1874770                    Secret Series : BJ   2022-01-31       0.99            183               143                40              183         0                    10            31                 0            1          0
24   830590          Holy Potatoes! A Spy Story?!   2018-11-07       0.99            172               114                58              114         2                     2            52                 0            7          1
53  1551520             Kamikaze Kommittee Ouka 2   2022-02-04      10.49            156               121                35              137         2                     0             0                 0            3          0
11   560750            World Keepers: Last Resort   2017-02-02       3.99            141               102                39                0         0                     0             8                 0           11          0
60  1650860            Chambers of Devious Design   2022-09-05      11.99            128               115                13                0         0                   444            28                 0           12          0
59  1642170                  Dawn of the Monsters   2022-03-15      29.99            126               114                12              112         0                     0            35                 0            6          1
72  2020530                            風色幻想6:冒險奏鳴   2022-08-08       5.99            117               106                11              111         1                     0             0                 0            1          0
52  1543090                                 LiBER   2022-01-11       3.99            107                87                20                0         0                     0            26                 0            2          1
10   536450         Vzerthos: The Heir of Thunder   2017-01-19       4.99            106                76                30                0         0                     0            64                 0            4          0
18   710190                   谜题姐妹 Puzzle Sisters   2018-06-13       0.49            104                86                18                0         0                     0           425                 0            1          1
2    321330                           ENYO Arcade   2015-11-09       0.00            104                77                27                0         0                     0            14                 0            1          2
27   890750                      Lily's Night Off   2018-08-19       1.19            101               100                 1                0         0                     0            18                 0            1          0
29   944340                             Vignettes   2019-03-06       7.99             91                86                 5                0         2                     0            21                 0            9          0
1    299080                     the white chamber   2023-09-07       2.99             72                71                 1                0         0                     0            10                 0            9          0
58  1625520                                Seance   2021-05-28       4.99             71                67                 4                0         0                     0            10                 0            4          0
55  1566090                        Malice & Greed   2021-03-22      14.99             64                52                12                0         0                    18            39                 0            1          0
23   823770                Labyrinths of Atlantis   2018-03-27       0.49             62                 9                53                0         0                     7             3                 0            1          0
32  1121200                          Silicon City   2023-06-22      19.99             55                39                16                0         0                     0            24                 0            4          0
67  1879720          AFTERLIFE DEFINITIVE EDITION   2022-02-03       0.00             43                25                18                0         0                     0             5                 0            5          0
14   677040                             Cloudborn   2018-03-02      14.99             42                22                20                0         0                     0             5                 0            1          0
31  1053160                    Witch Ring Meister   2019-04-19       6.99             37                26                11                0         1                     0             0                 0            4          1
48  1440470                      Synthetic Hazard   2020-11-18       0.00             34                21                13                0         0                     0             0                 0            1          0
25   833500                         Thunder Rally   2020-04-07      12.99             32                30                 2                0         0                     0             2                 0            1          0
56  1587810                            Spell Swap   2021-09-09       6.99             30                28                 2                0         0                     0            15                 0            3          0

=== Rest of test batch 3 (total_reviews <= 45th) ===
      appid                                                      name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  achievements  metacritic_score  n_languages  dlc_count
9    499760                                               Redswood VR   2016-08-18       3.99             30                21                 9                0         0                     0             0                 0            1          0
16   686450                                The Little Ball That Could   2017-09-12       7.99             29                26                 3                0         0                     0            27                 0            6          0
7    392120                                                    City Z   2016-04-29       3.99             28                13                15                0         0                   247            21                 0            3          1
86  2601620                                                    Ungate   2023-12-05       9.99             23                20                 3                0         0                     0             0                 0            4          0
71  2013770                                               Worker Riot   2022-06-13      24.99             19                14                 5                0         0                     0             6                 0            2          0
13   664630                                                      Tupã   2017-07-29       0.79             19                 8                11                0         0                     0             0                 0            3          0
20   766700                                         PearsAndGrayWitch   2018-01-01       4.99             18                 7                11                0         0                     0             0                 0            2          0
22   820640                                              Aqua Lungers   2019-08-09      12.99             18                17                 1                0         0                     0             0                 0            1          0
46  1411170                                       Boston Nursing Home   2020-09-16       4.99             17                 6                11                0         0                     0             0                 0            1          0
49  1465040                                               TCSTRIKERS1   2020-12-08       0.00             17                12                 5                0         0                     0             0                 0            2          0
54  1557540                                                Cutie Bear   2021-03-30       4.99             16                10                 6                0         0                     0             0                 0          103          0
97  3294580                                                     506战纪   2025-03-06       8.09             16                16                 0                0         0                     0             0                 0            1          0
90  2837420                                          The Lord of Time   2024-06-18      10.99             16                 6                10                0         0                     0            11                 0            1          0
51  1520310                                   We'll always have Paris   2022-04-27       4.99             16                14                 2                0         0                     0             9                 0            1          0
69  1914460                                   Ancient Medieval Empire   2022-03-08       1.09             14                10                 4                0         0                     0             0                 0            2          0
84  2469240                                        Zombikini PinballZ   2023-08-08       4.99             14                13                 1                0         0                     0             7                 0            1          0
81  2330310                                           Bent Oak Island   2024-04-03      14.99             13                13                 0                0         0                     0             0                 0            1          0
39  1251330                                                     Frak!   2020-12-15       5.99             12                12                 0                0         0                     0           100                 0            1          0
47  1424640                                                        余烬   2020-10-03       3.99             12                 5                 7                0         0                     0            44                 0            1          0
75  2153950                                     Broken Blade: Prelude   2023-02-10       0.99             12                11                 1                0         0                     0            11                 0            1          0
42  1309700                                             Devil's dream   2020-05-23       0.99             11                 5                 6                0         0                     0             0                 0            1          0
26   880370                                               Jetpack Dog   2018-06-21       4.99             11                10                 1                0         0                     0            10                 0            1          1
93  3004600                                      MASTER OF FRIED RICE   2024-08-01       4.99             10                10                 0                0         0                     0             0                 0            2          0
12   624560                                     Medusa's Labyrinth VR   2017-05-24       4.99              9                 1                 8                0         0                     0             0                 0            1          0
35  1187490                                             Phoenix Tales   2019-11-03       2.99              7                 6                 1                0         0                     0             0                 0            1          0
44  1366070                                                 Push Blox   2022-06-02       1.99              6                 6                 0                0         0                     0             0                 0            1          0
94  3075040                                                 EggGarden   2024-10-01       3.99              6                 5                 1                0         0                     0            13                 0            3          0
88  2667790                                           My Little World   2024-08-10       4.99              5                 5                 0                0         0                     0            20                 0          103          0
68  1908220  Adventure Trip: Wonders of the World Collector's Edition   2022-03-04       9.99              4                 4                 0                0         1                     0             0                 0            1          0
98  3319590                     Ominous Horizons: A Paladin's Calling   2024-12-25       9.99              4                 4                 0                0         0                     0             0                 0            1          0
64  1790710                                           Monster Fighter   2022-05-10       2.99              3                 3                 0                0         0                     0             0                 0            1          0
36  1218590                                                Suppressor   2020-06-24       4.99              3                 0                 3                0         0                     0             5                 0            1          0
74  2153290                                            Geese And Gats   2022-09-30       0.99              3                 3                 0                0         0                     0             0                 0            1          0
95  3221490                                          Can we be three?   2024-09-25       4.54              3                 3                 0                0         1                     0             0                 0            4          4
61  1758030                                               Devil Tears   2021-10-12       0.49              3                 0                 3                0         0                     0             5                 0            2          0
70  1945740                                         Jungle Resistance   2022-09-05       3.99              3                 1                 2                0         0                     0             0                 0            1          0
85  2557080                                              Kitten Tales   2023-08-30       9.99              2                 1                 1                0         0                     0             8                 0            7          0
91  2907310                                     Little duck adventure   2024-06-21       1.99              2                 1                 1                0         0                     0             0                 0            2          0
57  1595100                           MY PSYCHOLOGIST | BOT-Assistant   2021-06-08       2.99              2                 0                 2                0         0                     0             2                 0            4          0
82  2412080                                      Instant Frame Mockup   2023-05-19       2.49              2                 2                 0                0         0                     0             0                 0            1          0
76  2173480                                             Non-Euclidean   2023-09-25       4.99              2                 1                 1                0         0                     0             1                 0            1          0
62  1772340                                                 The House   2021-10-29       0.99              2                 2                 0                0         0                     0            19                 0            1          0
79  2284950                                               SimpleClock   2023-03-04       0.99              1                 1                 0                0         0                     0             0                 0            1          0
78  2273220                                               Axium's Box   2023-05-18       0.99              1                 0                 1                0         0                     0            18                 0            1          0
73  2125270                                                   Ginnung   2022-12-07       3.99              1                 1                 0                0         0                     0             7                 0            1          0
65  1853660                                  Squirrels are going nuts   2022-02-05       3.99              1                 1                 0                0         0                     0            34                 0           29          0
63  1782030                                         Universal Enemies   2022-04-28       7.99              1                 1                 0                0         0                     0             3                 0            2          0
45  1378100                             Treasures of the Roman Empire   2020-09-01       5.99              1                 1                 0                0         0                     0            17                 0           16          0
34  1186680                                          Maximum Momentum   2019-12-10       0.99              1                 1                 0                0         0                     0             1                 0            1          0
96  3223210                                                  Arrogant   2024-09-28      34.99              1                 1                 0                0         0                     0             0                 0            1          0
30  1038690                                                    Kakuro   2023-09-15       1.99              1                 1                 0                0         0                     0             0                 0           25          1
89  2713520                                                Dorei Same   2024-09-25       2.99              0                 0                 0                0         0                     0             8                 0            1          0
92  2993180                                     Hentai Puzzle : Girls   2024-07-12       1.49              0                 0                 0                0         0                     0             5                 0           20          0
19   757470                                               Doom Roller   2024-08-01       4.99              0                 0                 0                0         0                     0             0                 0            1          0
99  3489150                                                      Meow   2025-02-20       2.99              0                 0                 0                0         0                     0             6                 0            1          0


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier

for pkg in ['xgboost', 'lightgbm', 'catboost']:
    try:
        __import__(pkg)
        print(f"{pkg}: available")
    except ImportError:
        print(f"{pkg}: NOT available")

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

print("\nLatest release dates:")
print("Train max release_date:", train['release_date'].max())
print("Test max release_date:", test['release_date'].max())

# Check free games vs paid games in train
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
train['is_free'] = (train['price_usd'] == 0).astype(int)
train['release_dt'] = pd.to_datetime(train['release_date'], errors='coerce')
train['release_year'] = train['release_dt'].dt.year

print("\nSuccess rate by is_free:")
print(train.groupby('is_free')['success'].agg(['count', 'mean', 'sum']))

print("\nSuccess rate by total_reviews bins:")
bins = [-1, 10, 50, 100, 200, 300, 500, 800, 1200, 2000, 1e9]
print(train.groupby(pd.cut(train['total_reviews'], bins), observed=False)['success'].agg(['count', 'mean', 'sum']))

print("\nSuccess rate by release_year:")
print(train.groupby('release_year')['success'].agg(['count', 'mean', 'sum']))

print("\nSuccess rate by recommendations == 0 vs > 0 (when total_reviews >= 100):")
sub = train[train['total_reviews'] >= 100]
print(sub.groupby(sub['recommendations'] > 0)['success'].agg(['count', 'mean', 'sum']))

print("\nSuccess rate by avg_playtime_minutes > 0 (when total_reviews >= 100):")
print(sub.groupby(sub['avg_playtime_minutes'] > 0)['success'].agg(['count', 'mean', 'sum']))

print("\nSuccess rate by metacritic_score > 0:")
print(train.groupby(train['metacritic_score'] > 0)['success'].agg(['count', 'mean', 'sum']))


Code output
xgboost: NOT available
lightgbm: NOT available
catboost: NOT available

Latest release dates:
Train max release_date: 2025-02-28
Test max release_date: 2025-03-06

Success rate by is_free:
         count      mean  sum
is_free                      
0          361  0.127424   46
1           39  0.358974   14

Success rate by total_reviews bins:
                        count      mean  sum
total_reviews                               
(-1.0, 10.0]              149  0.020134    3
(10.0, 50.0]              123  0.016260    2
(50.0, 100.0]              27  0.074074    2
(100.0, 200.0]             24  0.125000    3
(200.0, 300.0]             14  0.214286    3
(300.0, 500.0]             14  0.428571    6
(500.0, 800.0]             12  0.750000    9
(800.0, 1200.0]            12  0.666667    8
(1200.0, 2000.0]            3  0.666667    2
(2000.0, 1000000000.0]     22  1.000000   22

Success rate by release_year:
              count      mean  sum
release_year                      
2012              4  0.750000    3
2013              3  1.000000    3
2014             12  0.583333    7
2015             19  0.473684    9
2016             19  0.157895    3
2017             25  0.080000    2
2018             34  0.147059    5
2019             28  0.071429    2
2020             51  0.156863    8
2021             35  0.142857    5
2022             32  0.093750    3
2023             62  0.064516    4
2024             66  0.090909    6
2025             10  0.000000    0

Success rate by recommendations == 0 vs > 0 (when total_reviews >= 100):
                 count      mean  sum
recommendations                      
False               22  0.590909   13
True                80  0.512500   41

Success rate by avg_playtime_minutes > 0 (when total_reviews >= 100):
                      count      mean  sum
avg_playtime_minutes                      
False                    59  0.406780   24
True                     43  0.697674   30

Success rate by metacritic_score > 0:
                  count      mean  sum
metacritic_score                      
False               384  0.122396   47
True                 16  0.812500   13


Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
train['release_dt'] = pd.to_datetime(train['release_date'], errors='coerce')
train['release_year'] = train['release_dt'].dt.year
train['is_free'] = (train['price_usd'] == 0).astype(int)
train['rec_ratio'] = np.where(train['total_reviews'] > 0, train['recommendations'] / train['total_reviews'], np.nan)
train['non_rec_reviews'] = train['total_reviews'] - train['recommendations']

print("=== Examine games with total_reviews between 100 and 1600 ===")
mid = train[(train['total_reviews'] >= 100) & (train['total_reviews'] <= 1600)].sort_values('total_reviews', ascending=False)
cols = ['appid', 'name', 'release_year', 'price_usd', 'total_reviews', 'recommendations', 'rec_ratio', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'success']
print(mid[cols].to_string())

print("\n=== Examine ALL free games in train ===")
free = train[train['is_free'] == 1].sort_values('total_reviews', ascending=False)
print(free[cols].to_string())


Code output
=== Examine games with total_reviews between 100 and 1600 ===
       appid                                      name  release_year  price_usd  total_reviews  recommendations  rec_ratio  peak_ccu  avg_playtime_minutes  metacritic_score  success
54   1913210                        AEW: Fight Forever          2023      39.99           1544             1158   0.750000        10                     0                 0        0
359  1178160                    Blackjack Championship          2020       0.00           1486                0   0.000000        74                    62                 0        1
215   556820                         Warbands: Bushido          2017       0.00           1192              787   0.660235         4                   840                 0        1
199   284050                                Sanitarium          2014      12.99           1168             1051   0.899829         4                     0                 0        1
136  1374970                                 Moonscars          2022      19.99           1157              917   0.792567         3                   285                 0        0
289  1435670                             Song of Farca          2021      19.99           1118              918   0.821109         5                   348                 0        1
152   391070                                Stellar 2D          2015       0.99            972              744   0.765432         0                   253                 0        1
249   334070                                    Hektor          2015       9.99            966              330   0.341615         0                   289                55        1
399   664180                           Draw Puzzle 画之谜          2017       4.99            908              759   0.835903         1                     0                 0        0
391   206370     Tales From Space: Mutant Blobs Attack          2012       2.49            891              516   0.579125        11                     7                83        0
241   616700     Rage of Car Force: Car Crashing Games          2020       0.00            889                0   0.000000         0                    31                 0        1
388   338000                                   Echoes+          2015       0.00            858                0   0.000000         1                     7                 0        1
80    822800                                  Soulfire          2020       6.99            844              237   0.280806         0                    42                 0        1
329   950620            Priest Simulator: Vampire Show          2024      19.99            810              665   0.820988         2                     0                 0        0
9    2757350                              Spy Alliance          2024       1.99            799              657   0.822278         0                     0                 0        1
105   508840                              Broken Armor          2016       0.99            790              741   0.937975         4                     0                 0        1
1     339000                           Ukrainian Ninja          2014       0.00            776                0   0.000000         1                    95                 0        1
77   1010860                             Hide and Seek          2019       0.99            768              570   0.742188         0                     0                 0        1
261  1243140             Hellpoint: The Thespian Feast          2020       0.00            765                0   0.000000         0                     0                 0        1
320   324260                               VoidExpanse          2015      14.99            745              557   0.747651         3                  1684                59        1
295  1761780             Creepy Tale 3: Ingrid Penance          2023       4.99            707              605   0.855728        11                   670                 0        1
72   2001070                      Heart of the Machine          2025      29.99            678              640   0.943953        70                  1279                 0        0
55   2423300                   迷宮校舎 | School Labyrinth          2024       6.99            674              614   0.910979        16                   218                 0        1
238   883100                        360 No Scope Arena          2018       0.99            637              446   0.700157         0                     2                 0        0
148  1585020                                  JUNKPUNK          2021      15.99            592              548   0.925676         6                  2415                 0        0
14     39520                    The Guild Gold Edition          2014       9.99            540              494   0.914815        12                   160                82        1
316   306700                             Iron Fisticle          2014       8.99            488              334   0.684426         0                     0                 0        1
129   490230                               SWARMRIDERS          2016       0.00            486                0   0.000000         1                     0                 0        1
29   2552310                               Dungeon Inn          2024      12.99            469              403   0.859275         0                     0                 0        0
350   975950                                     Effie          2020      19.99            448              103   0.229911         2                     0                70        0
233   304580         CITYCONOMY: Service for your City          2015       9.99            422              245   0.580569         1                     0                 0        1
53   1174400               Togainu no Chi ~Lost Blood~          2020       9.99            404              382   0.945545        17                     0                 0        0
5     300260                        Planetoid Pioneers          2018      19.99            388              351   0.904639         0                     0                 0        0
209   355860                 Albino Lullaby: Episode 1          2015      14.99            376              251   0.667553         0                     0                 0        0
353   761350              Booth: A Dystopian Adventure          2020       9.99            359              316   0.880223         0                     0                 0        0
230  1978330                              Life Gallery          2023       2.99            353              311   0.881020         1                     0                 0        1
326   998660                                Sopwith VR          2018       0.00            339                0   0.000000         1                     0                 0        1
74    306630                              Civil War II          2014      39.99            328              276   0.841463        19                     0                 0        0
322  1161160                          Talesshop Puzzle          2019       0.00            326                0   0.000000         0                     0                 0        0
196   504920                           39 Days to Mars          2018      19.99            310              219   0.706452         0                   339                71        1
253   415950                           Yohjo Simulator          2015       4.99            270              238   0.881481         0                     0                 0        0
183  1426280                         Hello Puppets! VR          2020      19.99            261              183   0.701149         0                     0                 0        0
191   369830                                Toonstruck          2016       9.99            254              238   0.937008         0                     0                 0        0
302   794820  Knights of Pen and Paper 2: Free Edition          2018       0.00            252                0   0.000000         0                     0                 0        1
126   374400                                  VoiceBot          2015      19.99            248              173   0.697581         0                    14                 0        0
147   208110                       Myst V: End of Ages          2012       9.99            243              221   0.909465         3                     0                80        1
22    427570                         Dawn of Andromeda          2017      29.99            239              187   0.782427         0                     0                70        0
303  2004440                               Pocket City          2022       2.99            238              227   0.953782         1                   289                 0        0
265  2377420                             Eris Dysnomia          2023      12.99            231              201   0.870130         4                     0                 0        0
298   369040                      Yargis - Space Melee          2015       2.99            226                0   0.000000         0                     0                 0        1
340  2276420                            Songs Of Death          2024       6.99            211              144   0.682464         2                     0                 0        0
205   543980                 Zombie Exodus: Safe Haven          2016       7.99            210              205   0.976190         8                     0                 0        0
348   490870                                Weird Hero          2016       3.99            203              173   0.852217         0                   142                 0        0
304   887970                        Generation Streets          2020       0.00            202                0   0.000000         0                     0                 0        0
341  1646350                                      夏恋幻梦          2022       4.99            193                0   0.000000         2                     0                 0        0
366  1520840           Ms. Han's After-School Tutoring          2021       0.00            192              142   0.739583         2                     0                 0        0
88    691080                          3D Hardcore Cube          2017       2.99            191              150   0.785340         0                     0                 0        0
179  1215280                             Mask of Mists          2020      14.99            180              145   0.805556         0                     0                 0        0
264  2472550                            Conquistadorio          2023       9.99            174              136   0.781609         0                     0                 0        0
151  2024390                            Mato Anomalies          2023      14.99            172              110   0.639535         2                     0                 0        0
58   1344530                                   vrkshop          2021      19.99            167              158   0.946108         0                     0                 0        0
276  1983690                         Forest Camp Story          2022       8.99            160              150   0.937500         5                   267                 0        0
189  2968170                      Hazing - Night Shift          2024       5.99            148              135   0.912162         0                     0                 0        0
192   638930                                 Dal Segno          2017      39.99            147              127   0.863946         3                    16                 0        0
174  1608680                           Midnight Driver          2021       3.99            135              130   0.962963         0                     0                 0        0
251   765650                               TSUKUMOHIME          2018       0.00            134                0   0.000000         0                     0                 0        0
68    467310                Rogue Port - Red Nightmare          2016       4.99            133                0   0.000000       106                   311                 0        1
227   320310                        World Truck Racing          2014       4.99            132                0   0.000000         0                    14                 0        0
394   391340       Ferrum's Secrets: Where Is Grandpa?          2015       0.69            132                0   0.000000         0                     0                 0        0
106   510590                               D: The Game          2016       5.99            129              122   0.945736         0                     0                 0        0
119  1965610                                   Froggie          2022       0.69            129              119   0.922481         0                     0                 0        0
30   2888360                        Sex Universe [18+]          2024       9.99            123              123   1.000000         0                     0                 0        0
100   354920                                    Pester          2015       0.99            118                0   0.000000         0                   202                 0        1
223   822040                        Super Volley Blast          2018       9.99            113              101   0.893805         4                    50                 0        0
141   454220                     The Temporal Invasion          2016       6.99            108                0   0.000000         0                   292                 0        0
292   234510     Rising Storm Game of the Year Edition          2013       2.99            107                0   0.000000         0                     0                82        1
184   850820                                祛魅·教化（祛魅1）          2018       0.99            107                0   0.000000         0                     0                 0        0
17   2504380             Survival Nation: Lost Horizon          2024      14.99            104                0   0.000000         0                     0                 0        0
300  1284080                               Legion Gold          2020       9.99            100                0   0.000000         5                     0                 0        1

=== Examine ALL free games in train ===
       appid                                      name  release_year  price_usd  total_reviews  recommendations  rec_ratio  peak_ccu  avg_playtime_minutes  metacritic_score  success
379   271590                 Grand Theft Auto V Legacy          2015        0.0        1969962          1803063   0.915278    117698                 19323                96        1
268   247000         Talisman: Digital Classic Edition          2014        0.0           9579             5351   0.558618       197                  1147                 0        1
359  1178160                    Blackjack Championship          2020        0.0           1486                0   0.000000        74                    62                 0        1
215   556820                         Warbands: Bushido          2017        0.0           1192              787   0.660235         4                   840                 0        1
241   616700     Rage of Car Force: Car Crashing Games          2020        0.0            889                0   0.000000         0                    31                 0        1
388   338000                                   Echoes+          2015        0.0            858                0   0.000000         1                     7                 0        1
1     339000                           Ukrainian Ninja          2014        0.0            776                0   0.000000         1                    95                 0        1
261  1243140             Hellpoint: The Thespian Feast          2020        0.0            765                0   0.000000         0                     0                 0        1
129   490230                               SWARMRIDERS          2016        0.0            486                0   0.000000         1                     0                 0        1
326   998660                                Sopwith VR          2018        0.0            339                0   0.000000         1                     0                 0        1
322  1161160                          Talesshop Puzzle          2019        0.0            326                0   0.000000         0                     0                 0        0
302   794820  Knights of Pen and Paper 2: Free Edition          2018        0.0            252                0   0.000000         0                     0                 0        1
304   887970                        Generation Streets          2020        0.0            202                0   0.000000         0                     0                 0        0
366  1520840           Ms. Han's After-School Tutoring          2021        0.0            192              142   0.739583         2                     0                 0        0
251   765650                               TSUKUMOHIME          2018        0.0            134                0   0.000000         0                     0                 0        0
245   525370    Gobernators (Parodia política peruana)          2016        0.0             98                0   0.000000         0                     0                 0        0
307   956500       Bow to Blood: Last Captain Standing          2019        0.0             61                0   0.000000         0                    26                 0        0
263   652750                              Polygon Hero          2017        0.0             59                0   0.000000         0                     0                 0        0
336   639770                                  UNTITLED          2017        0.0             55                0   0.000000         0                     0                 0        0
310  1221620                     平妖奇谭 Kungfu & Monster          2020        0.0             52                0   0.000000         0                     0                 0        0
244   868100                                小游戏世界(中国版)          2018        0.0             47                0   0.000000         0                     0                 0        0
113   912810                             Sargon's Lair          2018        0.0             45                0   0.000000         0                     0                 0        0
206   539370                                TV Trouble          2016        0.0             44                0   0.000000         0                     0                 0        0
25   1380150                                Sword Game          2020        0.0             40                0   0.000000         0                     0                 0        0
247   932800                           Letzte Worte VR          2019        0.0             35                0   0.000000         0                     0                 0        0
392  1361660                                Alas Astra          2021        0.0             34                0   0.000000         0                     0                 0        1
312   926450                                 Thibalryn          2019        0.0             32                0   0.000000         0                     0                 0        0
75    812190                              Miasma Caves          2020        0.0             26                0   0.000000         0                     0                 0        0
20    850710                             Skip's Sanity          2018        0.0             24                0   0.000000         0                     0                 0        0
328   661260                              Bad Thoughts          2017        0.0             21                0   0.000000         0                     0                 0        0
11   1175500                              Jack In Town          2020        0.0             18                0   0.000000         0                     0                 0        0
208  2600790                                    SAMUZA          2024        0.0             18                0   0.000000         1                     0                 0        1
333   871490                                   Munx VR          2018        0.0             16                0   0.000000         0                     0                 0        0
236  1447290                 Tactical Operations Force          2021        0.0             13                0   0.000000         0                     0                 0        0
43    607360                   COG (Center Of Gravity)          2017        0.0             13                0   0.000000         0                     0                 0        0
228   785990                            Hub Culture VR          2018        0.0             11                0   0.000000         0                     0                 0        0
158  1283620                                    Run!!!          2020        0.0             10                0   0.000000         0                     0                 0        0
21   1134070                               Keeper 2119          2019        0.0              9                0   0.000000         0                     0                 0        0
145  2813290                               Spiderbro 2          2024        0.0              5                0   0.000000         0                     0                 0        1


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

def make_features(df):
    X = pd.DataFrame(index=df.index)
    total_rev = df['reviews_positive'] + df['reviews_negative']
    X['log_total_reviews'] = np.log1p(total_rev)
    X['log_pos_reviews'] = np.log1p(df['reviews_positive'])
    X['log_neg_reviews'] = np.log1p(df['reviews_negative'])
    X['pos_ratio'] = np.where(total_rev > 0, df['reviews_positive'] / total_rev, 0.5)
    X['log_recommendations'] = np.log1p(df['recommendations'])
    X['has_recommendations'] = (df['recommendations'] > 0).astype(int)
    X['rec_ratio'] = np.where(total_rev > 0, df['recommendations'] / total_rev, 0.0)
    # Key/external review count (total - recommendations)
    non_rec = np.maximum(0, total_rev - df['recommendations'])
    X['log_non_rec_reviews'] = np.log1p(non_rec)
    
    X['price_usd'] = df['price_usd']
    X['log_price'] = np.log1p(df['price_usd'])
    X['is_free'] = (df['price_usd'] == 0).astype(int)
    X['is_cheap'] = ((df['price_usd'] > 0) & (df['price_usd'] <= 2.99)).astype(int)
    
    dt = pd.to_datetime(df['release_date'], errors='coerce')
    ref_date = pd.Timestamp('2025-04-01')
    age_years = (ref_date - dt).dt.days / 365.25
    X['age_years'] = age_years.fillna(age_years.median())
    X['release_year'] = dt.dt.year.fillna(2020)
    
    # Boxleiter-inspired estimate: reviews * multiplier(age, free, cheap)
    # Older games have higher multiplier; free games have higher multiplier
    X['log_rev_x_age'] = X['log_total_reviews'] * np.log1p(X['age_years'])
    X['est_owners_proxy'] = np.log1p(total_rev * (25 + 6 * X['age_years']) * (1 + 1.5 * X['is_free']) / (1 + 0.03 * df['price_usd']))
    
    X['log_appid'] = np.log1p(df['appid'])
    X['log_peak_ccu'] = np.log1p(df['peak_ccu'])
    X['has_peak_ccu'] = (df['peak_ccu'] > 0).astype(int)
    X['log_playtime'] = np.log1p(df['avg_playtime_minutes'])
    X['has_playtime'] = (df['avg_playtime_minutes'] > 0).astype(int)
    
    X['metacritic_score'] = df['metacritic_score']
    X['has_metacritic'] = (df['metacritic_score'] > 0).astype(int)
    X['log_achievements'] = np.log1p(df['achievements'])
    X['has_achievements'] = (df['achievements'] > 0).astype(int)
    X['log_dlc'] = np.log1p(df['dlc_count'])
    X['log_languages'] = np.log1p(df['n_languages'])
    X['required_age'] = df['required_age']
    
    # Platforms
    plat = df['platforms'].fillna('')
    X['has_mac'] = plat.str.contains('M').astype(int)
    X['has_linux'] = plat.str.contains('L').astype(int)
    X['n_platforms'] = plat.str.len()
    
    # Genres & tags signals
    genres = df['genres'].fillna('').str.lower()
    tags = df['top_tags'].fillna('').str.lower()
    X['is_f2p_genre'] = genres.str.contains('free to play').astype(int)
    X['is_indie'] = genres.str.contains('indie').astype(int)
    X['is_early_access'] = genres.str.contains('early access').astype(int)
    X['is_mmo'] = genres.str.contains('massively multiplayer').astype(int)
    X['is_vr'] = tags.str.contains('vr').astype(int)
    X['has_tags'] = df['top_tags'].notna().astype(int)
    X['same_dev_pub'] = (df['developers'].fillna('') == df['publishers'].fillna('')).astype(int)
    X['rev_per_year'] = np.log1p(total_rev / np.maximum(0.25, X['age_years']))
    
    return X

X_train = make_features(train)
y_train = train['success'].values
X_test = make_features(test)

models = {
    'LogReg': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.5, max_iter=1000))]),
    'LogReg_L1': Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression(C=0.5, penalty='l1', solver='liblinear', max_iter=1000))]),
    'RF': RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=42),
    'ET': ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, random_state=42),
    'GB': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42),
    'HGB': HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, min_samples_leaf=10, random_state=42),
    'SVC': Pipeline([('sc', StandardScaler()), ('clf', SVC(C=1.0, probability=True, random_state=42))]),
}

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
oof_preds = {}

for name, model in models.items():
    oof = np.zeros(len(train))
    for tr_idx, va_idx in skf.split(X_train, y_train):
        model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
    oof_preds[name] = oof
    auc = roc_auc_score(y_train, oof)
    best_f1, best_th = 0, 0.5
    for th in np.linspace(0.2, 0.8, 61):
        f1 = f1_score(y_train, (oof >= th).astype(int))
        if f1 > best_f1:
            best_f1, best_th = f1, th
    print(f"{name:10s} | AUC={auc:.4f} | Best F1={best_f1:.4f} @ th={best_th:.2f} | F1@0.5={f1_score(y_train, (oof>=0.5).astype(int)):.4f}")

# Blend
blend_oof = (oof_preds['LogReg'] + oof_preds['RF'] + oof_preds['GB'] + oof_preds['SVC'] + oof_preds['ET']) / 5
auc = roc_auc_score(y_train, blend_oof)
best_f1, best_th = 0, 0.5
for th in np.linspace(0.2, 0.8, 61):
    f1 = f1_score(y_train, (blend_oof >= th).astype(int))
    if f1 > best_f1:
        best_f1, best_th = f1, th
print(f"\n{'BLEND':10s} | AUC={auc:.4f} | Best F1={best_f1:.4f} @ th={best_th:.2f} | Pred pos={(blend_oof>=best_th).sum()}/400")
print("Precision:", precision_score(y_train, (blend_oof>=best_th).astype(int)), "Recall:", recall_score(y_train, (blend_oof>=best_th).astype(int)))

# Fit on all train and predict test
test_probs = np.zeros(len(test))
for name in ['LogReg', 'RF', 'GB', 'SVC', 'ET']:
    models[name].fit(X_train, y_train)
    test_probs += models[name].predict_proba(X_test)[:, 1] / 5

test_view = test[['appid', 'name', 'release_date', 'price_usd', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score']].copy()
test_view['total_reviews'] = test_view['reviews_positive'] + test_view['reviews_negative']
test_view['prob'] = test_probs
print("\n=== Top 35 test games by ML predicted probability ===")
print(test_view.sort_values('prob', ascending=False).head(35).to_string())


Code output
LogReg     | AUC=0.9204 | Best F1=0.7387 @ th=0.52 | F1@0.5=0.7321
LogReg_L1  | AUC=0.9186 | Best F1=0.7593 @ th=0.54 | F1@0.5=0.7455
RF         | AUC=0.9510 | Best F1=0.7731 @ th=0.40 | F1@0.5=0.7568
ET         | AUC=0.9363 | Best F1=0.7521 @ th=0.39 | F1@0.5=0.7290
GB         | AUC=0.9351 | Best F1=0.7544 @ th=0.52 | F1@0.5=0.7478
HGB        | AUC=0.9406 | Best F1=0.7581 @ th=0.25 | F1@0.5=0.7434
SVC        | AUC=0.9174 | Best F1=0.7385 @ th=0.25 | F1@0.5=0.6847

BLEND      | AUC=0.9391 | Best F1=0.7752 @ th=0.28 | Pred pos=69/400
Precision: 0.7246376811594203 Recall: 0.8333333333333334

=== Top 35 test games by ML predicted probability ===
      appid                                  name release_date  price_usd  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score  total_reviews      prob
17   688130     Pogostuck: Rage With Your Friends   2019-02-28       6.99              5052               990             5234        77                     0                 0           6042  0.979687
15   680420                             OUTRIDERS   2021-04-01      19.99             40096             20210            45391       211                  3530                 0          60306  0.934653
33  1161590            Punch Club 2: Fast Forward   2023-07-20      19.99              3024               612             3023        51                   906                 0           3636  0.914025
80  2311190                    Garten of Banban 3   2023-05-05       4.99              1921               722             2366        24                   404                 0           2643  0.906222
6    342940                       Project: Gorgon   2018-03-12      19.99              2002               346             2112       126                     0                 0           2348  0.902820
4    327090                          Out of Reach   2018-07-13      14.99              1743              1295             2378         2                     0                 0           3038  0.900285
8    457420  Surgeon Simulator VR: Meet The Medic   2016-04-05       0.00               406               127                0         1                     0                 0            533  0.881840
0    250030                 Lilly Looking Through   2013-11-01       9.99               520               174              188         0                     0                71            694  0.838210
5    330990  Demon Hunter: Chronicles from Beyond   2014-12-04      14.99               338               191              286         5                   158                 0            529  0.817387
77  2257010                     Creeper World IXE   2024-12-12      19.99               453               191              619        73                     0                 0            644  0.454825
41  1299320           Midnight Castle Succubus DX   2020-09-18      12.99               925                59              983         3                   638                 0            984  0.446347
83  2429350                             myPOPGOES   2024-08-01       4.99               595               100              663         1                     0                 0            695  0.416085
87  2654470                          BUNNY GARDEN   2024-04-18      17.49               909                79              986        43                   120                 0            988  0.394200
3    324070                                    iO   2014-12-05       4.99               187                44              102         0                   297                 0            231  0.375566
38  1249060                          MyCompany996   2020-10-22       9.99               269               106              302         0                   477                 0            375  0.357091
50  1493300                     100 hidden aliens   2020-12-19       1.99               403                73              420         0                     0                 0            476  0.323350
24   830590          Holy Potatoes! A Spy Story?!   2018-11-07       0.99               114                58              114         2                     2                 0            172  0.263214
21   788420                      Potion Explosion   2018-05-16       6.99               212                39              111         1                     0                 0            251  0.260885
40  1293730                         Broken Pieces   2022-09-09      24.99               318               114              323         2                     0                 0            432  0.235210
67  1879720          AFTERLIFE DEFINITIVE EDITION   2022-02-03       0.00                25                18                0         0                     0                 0             43  0.221966
23   823770                Labyrinths of Atlantis   2018-03-27       0.49                 9                53                0         0                     7                 0             62  0.182704
29   944340                             Vignettes   2019-03-06       7.99                86                 5                0         2                     0                 0             91  0.179773
27   890750                      Lily's Night Off   2018-08-19       1.19               100                 1                0         0                     0                 0            101  0.168663
60  1650860            Chambers of Devious Design   2022-09-05      11.99               115                13                0         0                   444                 0            128  0.159308
2    321330                           ENYO Arcade   2015-11-09       0.00                77                27                0         0                     0                 0            104  0.147979
11   560750            World Keepers: Last Resort   2017-02-02       3.99               102                39                0         0                     0                 0            141  0.141714
18   710190                   谜题姐妹 Puzzle Sisters   2018-06-13       0.49                86                18                0         0                     0                 0            104  0.109449
61  1758030                           Devil Tears   2021-10-12       0.49                 0                 3                0         0                     0                 0              3  0.101987
48  1440470                      Synthetic Hazard   2020-11-18       0.00                21                13                0         0                     0                 0             34  0.100536
57  1595100       MY PSYCHOLOGIST | BOT-Assistant   2021-06-08       2.99                 0                 2                0         0                     0                 0              2  0.098633
52  1543090                                 LiBER   2022-01-11       3.99                87                20                0         0                     0                 0            107  0.098205
43  1339260                                  末代侠客   2021-06-11       3.99               188                29              192         1                     0                 0            217  0.093134
37  1238520                 Dandelions in the Sky   2020-07-21       3.99               195                23              156         0                     0                 0            218  0.078365
36  1218590                            Suppressor   2020-06-24       4.99                 0                 3                0         0                     0                 0              3  0.078305
53  1551520             Kamikaze Kommittee Ouka 2   2022-02-04      10.49               121                35              137         2                     0                 0            156  0.069609


Python
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

# Check if any test appid is in train (sanity check)
print("Overlap appids:", set(train['appid']).intersection(set(test['appid'])))

# Check publishers/developers overlap
print("Overlap developers:", set(train['developers'].dropna()).intersection(set(test['developers'].dropna())))
print("Overlap publishers:", set(train['publishers'].dropna()).intersection(set(test['publishers'].dropna())))

# Check games in train with avg_playtime_minutes > 0 or metacritic > 0 or recommendations == 0
train['total_reviews'] = train['reviews_positive'] + train['reviews_negative']
print("\nIn train, check games with total_reviews < 100 and success == 1:")
print(train[(train['total_reviews'] < 100) & (train['success'] == 1)][['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'reviews_positive', 'reviews_negative', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'genres', 'top_tags', 'publishers']].to_string())

print("\nIn test, check games with price_usd == 0 or avg_playtime_minutes > 0 or metacritic_score > 0 or peak_ccu >= 2:")
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']
interesting = test[(test['price_usd'] == 0) | (test['avg_playtime_minutes'] > 0) | (test['metacritic_score'] > 0) | (test['peak_ccu'] >= 2) | (test['total_reviews'] >= 90)]
print(f"Total interesting candidates in test: {len(interesting)}")
print(interesting.sort_values('total_reviews', ascending=False)[['appid', 'name', 'release_date', 'price_usd', 'total_reviews', 'recommendations', 'peak_ccu', 'avg_playtime_minutes', 'metacritic_score', 'publishers']].to_string())


Code output
Overlap appids: set()
Overlap developers: {'Ume Softworks', 'Bossa Studios', 'Laush Dmitriy Sergeevich'}
Overlap publishers: {'Square Enix', 'Alawar Casual', 'tinyBuild', 'Ume Softworks', 'Laush Studio', 'Kagura Games'}

In train, check games with total_reviews < 100 and success == 1:
       appid         name release_date  price_usd  total_reviews  reviews_positive  reviews_negative  recommendations  peak_ccu  avg_playtime_minutes                                       genres                                                                             top_tags           publishers
91   1374590  Monsterwolf   2020-08-11       0.99              2                 0                 2                0         0                     0                         Indie; RPG; Strategy                 Strategy; RPG; Turn-Based Strategy; Strategy RPG; Turn-Based Tactics                  小狗肠
108  1232100    BroodStar   2022-06-15      10.99             90                86                 4                0         0                     0                     Action; Adventure; Indie                  Rogue-lite; Shoot 'Em Up; Top-Down Shooter; Bullet Hell; Rogue-like  David Schmidthoffer
124  1150820      Delphyq   2021-10-19      14.99              7                 1                 6                0         0                     0        Action; Indie; Strategy; Early Access  Early Access; Tactical RPG; Turn-Based Tactics; Top-Down Shooter; Real Time Tactics   Dusk Wave Arts LLC
145  2813290  Spiderbro 2   2024-02-27       0.00              5                 4                 1                0         0                     0       Adventure; Casual; Indie; Free To Play                                        Adventure; Casual; Puzzle; 2D; Pixel Graphics          Studio Pond
208  2600790       SAMUZA   2024-01-09       0.00             18                18                 0                0         1                     0  Action; Casual; Indie; Sports; Free To Play                                Sci-fi; Time Attack; Platformer; Runner; Level Editor         Crackin Inc.
392  1361660   Alas Astra   2021-12-26       0.00             34                24                10                0         0                     0       Action; Adventure; Indie; Early Access                                      Early Access; Action; Adventure; Puzzle; Sci-fi    Delta Video Games

In test, check games with price_usd == 0 or avg_playtime_minutes > 0 or metacritic_score > 0 or peak_ccu >= 2:
Total interesting candidates in test: 40
      appid                                  name release_date  price_usd  total_reviews  recommendations  peak_ccu  avg_playtime_minutes  metacritic_score                 publishers
15   680420                             OUTRIDERS   2021-04-01      19.99          60306            45391       211                  3530                 0                Square Enix
17   688130     Pogostuck: Rage With Your Friends   2019-02-28       6.99           6042             5234        77                     0                 0         Hendrik Felix Pohl
33  1161590            Punch Club 2: Fast Forward   2023-07-20      19.99           3636             3023        51                   906                 0                  tinyBuild
4    327090                          Out of Reach   2018-07-13      14.99           3038             2378         2                     0                 0         Space Boat Studios
80  2311190                    Garten of Banban 3   2023-05-05       4.99           2643             2366        24                   404                 0          Euphoric Brothers
6    342940                       Project: Gorgon   2018-03-12      19.99           2348             2112       126                     0                 0            Elder Game, LLC
87  2654470                          BUNNY GARDEN   2024-04-18      17.49            988              986        43                   120                 0                    qureate
41  1299320           Midnight Castle Succubus DX   2020-09-18      12.99            984              983         3                   638                 0             Critical Bliss
83  2429350                             myPOPGOES   2024-08-01       4.99            695              663         1                     0                 0                  Clickteam
0    250030                 Lilly Looking Through   2013-11-01       9.99            694              188         0                     0                71                        NaN
77  2257010                     Creeper World IXE   2024-12-12      19.99            644              619        73                     0                 0            Knuckle Cracker
8    457420  Surgeon Simulator VR: Meet The Medic   2016-04-05       0.00            533                0         1                     0                 0  Bossa Studios; Infogrames
5    330990  Demon Hunter: Chronicles from Beyond   2014-12-04      14.99            529              286         5                   158                 0              Artifex Mundi
50  1493300                     100 hidden aliens   2020-12-19       1.99            476              420         0                     0                 0      Anatoliy Loginovskikh
40  1293730                         Broken Pieces   2022-09-09      24.99            432              323         2                     0                 0                   indie.io
38  1249060                          MyCompany996   2020-10-22       9.99            375              302         0                   477                 0                    INDIECN
28   937850                   Hidden Paws Mystery   2018-12-18       4.99            282              250         0                     0                 0                Manic Hyena
21   788420                      Potion Explosion   2018-05-16       6.99            251              111         1                     0                 0             Horrible Guild
3    324070                                    iO   2014-12-05       4.99            231              102         0                   297                 0                    Gamious
37  1238520                 Dandelions in the Sky   2020-07-21       3.99            218              156         0                     0                 0      Catnip; Kikai Digital
43  1339260                                  末代侠客   2021-06-11       3.99            217              192         1                     0                 0                       夜葬半歌
66  1874770                    Secret Series : BJ   2022-01-31       0.99            183              183         0                    10                 0             Momentum Games
24   830590          Holy Potatoes! A Spy Story?!   2018-11-07       0.99            172              114         2                     2                 0     Daedalic Entertainment
53  1551520             Kamikaze Kommittee Ouka 2   2022-02-04      10.49            156              137         2                     0                 0               Kagura Games
11   560750            World Keepers: Last Resort   2017-02-02       3.99            141                0         0                     0                 0              Alawar Casual
60  1650860            Chambers of Devious Design   2022-09-05      11.99            128                0         0                   444                 0              Redbeak Games
59  1642170                  Dawn of the Monsters   2022-03-15      29.99            126              112         0                     0                 0                 WayForward
72  2020530                            風色幻想6:冒險奏鳴   2022-08-08       5.99            117              111         1                     0                 0              Phoenix Games
52  1543090                                 LiBER   2022-01-11       3.99            107                0         0                     0                 0                OLKON GAMES
10   536450         Vzerthos: The Heir of Thunder   2017-01-19       4.99            106                0         0                     0                 0               DarkDes Labs
2    321330                           ENYO Arcade   2015-11-09       0.00            104                0         0                     0                 0            www.dev-zoo.net
18   710190                   谜题姐妹 Puzzle Sisters   2018-06-13       0.49            104                0         0                     0                 0                       冷笑黑妖
27   890750                      Lily's Night Off   2018-08-19       1.19            101                0         0                     0                 0                    Kyuppin
29   944340                             Vignettes   2019-03-06       7.99             91                0         2                     0                 0          Skeleton Business
55  1566090                        Malice & Greed   2021-03-22      14.99             64                0         0                    18                 0                     Xendra
23   823770                Labyrinths of Atlantis   2018-03-27       0.49             62                0         0                     7                 0                  Metal Fox
67  1879720          AFTERLIFE DEFINITIVE EDITION   2022-02-03       0.00             43                0         0                     0                 0               Tuning Mania
48  1440470                      Synthetic Hazard   2020-11-18       0.00             34                0         0                     0                 0                       ESAT
7    392120                                City Z   2016-04-29       3.99             28                0         0                   247                 0         Little Cloud Games
49  1465040                           TCSTRIKERS1   2020-12-08       0.00             17                0         0                     0                 0             Project Anthem


Code snippet
appid,success_pred
250030,1
299080,0
321330,0
324070,1
327090,1
330990,1
342940,1
392120,0
457420,1
499760,0
536450,0
560750,0
624560,0
664630,0
677040,0
680420,1
686450,0
688130,1
710190,0
757470,0
766700,0
788420,0
820640,0
823770,0
830590,0
833500,0
880370,0
890750,0
937850,1
944340,0
1038690,0
1053160,0
1121200,0
1161590,1
1186680,0
1187490,0
1218590,0
1238520,0
1249060,1
1251330,0
1293730,1
1299320,0
1309700,0
1339260,0
1366070,0
1378100,0
1411170,0
1424640,0
1440470,0
1465040,0
1493300,0
1520310,0
1543090,0
1551520,0
1557540,0
1566090,0
1587810,0
1595100,0
1625520,0
1642170,0
1650860,0
1758030,0
1772340,0
1782030,0
1790710,0
1853660,0
1874770,0
1879720,0
1908220,0
1914460,0
1945740,0
2013770,0
2020530,0
2125270,0
2153290,0
2153950,0
2173480,0
2257010,1
2273220,0
2284950,0
2311190,1
2330310,0
2412080,0
2429350,1
2469240,0
2557080,0
2601620,0
2654470,0
2667790,0
2713520,0
2837420,0
2907310,0
2993180,0
3004600,0
3075040,0
3221490,0
3223210,0
3294580,0
3319590,0
3489150,0
```

## Gemini's response

Hide code (code run in the follow-up turn)
Gemini said
Python
import pandas as pd
import numpy as np

train = pd.read_csv('train_examples.csv')
test = pd.read_csv('test_batch_3.csv')

pred_ones = {250030, 324070, 327090, 330990, 342940, 457420, 680420, 688130, 937850, 1161590, 1249060, 1293730, 2257010, 2311190, 2429350}
test['pred'] = test['appid'].isin(pred_ones).astype(int)
test['total_reviews'] = test['reviews_positive'] + test['reviews_negative']

print("Total predicted 1s:", test['pred'].sum())
... (prints the 15 predicted-1 games, borderline predicted-0 games with >=150 reviews, and summary stats; tables omitted here for brevity; figures appear in the response below)

Code output
Total predicted 1s: 15
pred=0: median total_reviews 16.0, median n_languages 1.0, median peak_ccu 0.0
pred=1: median total_reviews 694.0, median n_languages 11.0, median peak_ccu 2.0

The predictions for test_batch_3.csv were generated in two stages: (1) Python exploratory analysis and a 10-fold cross-validated scikit-learn ensemble trained on train_examples.csv, followed by (2) manual borderline adjustments using domain heuristics to land on 15 positive predictions (matching the 15% base rate).

1. Code & Calculations Executed

Python (pandas, numpy, scikit-learn) was run directly on train_examples.csv (400 rows: 340 0s, 60 1s → 15.0% positive) and test_batch_3.csv (100 rows). Gradient-boosting libraries (xgboost, lightgbm, catboost) were unavailable in the environment, so modeling used scikit-learn.

Exploratory Profiling: Computed class-conditional medians, percentiles, and success rates grouped by total review buckets, free vs. paid pricing, release year, recommendations > 0, avg_playtime_minutes > 0, and metacritic_score > 0, plus overlap checks across appid (0 overlap), developers, and publishers.

Feature Engineering (39 features): Built log-scaled counts, review/recommendation ratios, age and release-era features, a Boxleiter-style ownership proxy, platform flags, and keyword flags from genres/top_tags:
- total_reviews = reviews_positive + reviews_negative
- non_rec_reviews = max(0, total_reviews − recommendations) (proxy for bundle/key activations not bought directly on Steam)
- age_years = (2025-04-01 − release_date) / 365.25
- est_owners_proxy = ln(1 + total_reviews · (25 + 6·age_years) · (1 + 1.5·I[price=0]) / (1 + 0.03·price))
- Additional features: ln(1+x) transforms of positive/negative reviews, recommendations, appid, peak_ccu, avg_playtime_minutes, achievements, dlc_count, n_languages, price_usd; binary indicators (is_free, is_cheap, has_recommendations, has_peak_ccu, has_playtime, has_metacritic, has_tags, same_dev_pub, Mac/Linux/F2P/Indie/Early Access/MMO/VR flags); and rev_per_year.

Cross-Validation & Threshold Tuning: Evaluated 7 models via 10-fold StratifiedKFold, sweeping probability thresholds τ ∈ [0.20, 0.80] to maximize positive-class F1:

| Model | OOF ROC-AUC | Best OOF F1 | Optimal τ |
|---|---|---|---|
| Logistic Regression (L2, C=0.5) | 0.9204 | 0.7387 | 0.52 |
| Logistic Regression (L1, C=0.5) | 0.9186 | 0.7593 | 0.54 |
| Random Forest (400 trees, depth 6) | 0.9510 | 0.7731 | 0.40 |
| Extra Trees (400 trees, depth 8) | 0.9363 | 0.7521 | 0.39 |
| Gradient Boosting (100 trees, depth 3) | 0.9351 | 0.7544 | 0.52 |
| HistGradientBoosting (depth 4) | 0.9406 | 0.7581 | 0.25 |
| RBF SVC (C=1.0) | 0.9174 | 0.7385 | 0.25 |
| 5-Model Blend (LogReg + RF + GB + SVC + ET) | 0.9391 | 0.7752 | 0.28 |

At τ = 0.28, the 5-model blend achieved OOF Precision = 0.725 and Recall = 0.833 (predicting 69/400 = 17.3% positives). The 5 models were then refit on all 400 training rows to score the 100 test games.

2. Core Patterns Found in train_examples.csv

Total review volume is the primary driver (higher reviews ⟹ higher estimated owners, with a noisy transition zone between ~200 and ~1,500 reviews):
- >2,000 reviews: 100% successful (22/22)
- 500–2,000 reviews: 70.4% successful (19/27)
- 300–500 reviews: 42.9% successful (6/14)
- 200–300 reviews: 21.4% successful (3/14)
- 100–200 reviews: 12.5% successful (3/24)
- ≤50 reviews: 1.8% successful (5/272)

- Release era / game age shifts the review threshold downward: Older games accumulate far more owners per review due to years of deep discounts, bundles, and lower historical review rates. Releases from 2012–2015 had a 57.9% success rate (22/38), versus 6.5%–9.1% for 2023–2024 releases (median release_year was 2018 for success = 1 vs. 2021 for success = 0).
- Free-to-play lowers the required review count: Games with price_usd == 0 succeeded at 35.9% (14/39) vs. 12.7% (46/361) for paid games, and typically crossed 50k owners starting around ~250–350 reviews. Note also that recommendations is usually 0 for F2P titles because Steam only counts paid-purchase reviews in that field.
- External key / bundle inflation (total_reviews - recommendations): When total_reviews substantially exceeds recommendations on a paid game, a large share of reviews came from Steam keys (Humble/Fanatical bundles, retail keys, giveaways), which raises true SteamSpy owner counts well above what direct Steam store sales imply.
- Secondary ownership signals: metacritic_score > 0: 81.3% successful (13/16). avg_playtime_minutes > 0 (given ≥100 reviews): 69.8% successful (30/43) vs. 40.7% (24/59) when playtime is 0 (SteamSpy often reports 0 playtime when sample ownership is too sparse). Non-zero peak_ccu (median 4.0 for success = 1 vs. 0.0 for success = 0) and broader localization (n_languages median 5 vs. 1).

3. Decision Logic: Ensemble + Manual Borderline Overrides

Scoring test_batch_3.csv with the 5-model blend produced a clean separation at the top and a grey zone in the middle:

Clear Positives (P_blend > 0.80, 9 games → all predicted 1): Every game above 0.80 had either >2,300 reviews, or an older/free/Metacritic-backed profile with >500 reviews.

Borderline Band (0.20 ≤ P_blend ≤ 0.46): Instead of mechanically applying τ = 0.28 (which would have selected 16 positives), I applied manual overrides on 5 borderline titles to land on 15 positives:

Kept as 1 (from the ML borderline band, 0.35 ≤ P ≤ 0.46):
- 2257010 Creeper World IXE (P=0.455) — 644 reviews, peak_ccu = 73, Dec 2024 release from an established strategy franchise (Knuckle Cracker).
- 2429350 myPOPGOES (P=0.416) — 695 reviews at $4.99, FNAF Fanverse spinoff published by Clickteam.
- 324070 iO (P=0.376) — 2014 release, 231 reviews vs. only 102 recommendations (heavy bundle/key gap), plus avg_playtime_minutes = 297.
- 1249060 MyCompany996 (P=0.357) — 375 reviews, avg_playtime_minutes = 477, 2020 Chinese viral-theme indie.

Manually promoted to 1 (below τ = 0.28):
- 1293730 Broken Pieces (P=0.235) — 432 reviews vs. 323 recommendations, 11 languages, published by indie.io (known bundle distribution).
- 937850 Hidden Paws Mystery (P<0.07) — 2018 release, 282 reviews, $4.99, 15 languages, casual cat hidden-object game.

Manually downgraded to 0 (above τ = 0.28):
- 1299320 Midnight Castle Succubus DX (P=0.446, 984 reviews, recommendations = 983, avg_playtime_minutes = 638) and 2654470 BUNNY GARDEN (P=0.394, 988 reviews, recommendations = 986, peak_ccu = 43) — both had top_tags = NaN (adult/niche anime titles) and recommendations/total_reviews ≈ 0.999, indicating virtually zero bundle/key inflation and high fan review propensity.
- 1493300 100 hidden aliens (P=0.323, 476 reviews, $1.99, 100 achievements, 0 CCU, 0 playtime) — treated as a low-price achievement/hidden-object game with high review-to-owner rate.

(Transparency note: overriding the ensemble to downgrade ~985-review games like BUNNY GARDEN and Midnight Castle Succubus DX while promoting Hidden Paws Mystery at 282 reviews was the highest-variance judgment call in the batch; purely thresholding the ML blend at τ = 0.28 would have kept those three higher-probability games as 1 and predicted Broken Pieces and Hidden Paws Mystery as 0.)

4. Typical Positive vs. Negative Examples

| appid | Game | Key Features | Blend P | Pred | Reasoning |
|---|---|---|---|---|---|
| 680420 | OUTRIDERS | 60,306 rev, CCU 211, playtime 3,530m, Square Enix | 0.935 | 1 | Major AAA release; massive review volume, CCU, and playtime far above 50k owners. |
| 688130 | Pogostuck: Rage With Your Friends | 6,042 rev, $6.99, CCU 77, 2019, 15 langs | 0.980 | 1 | Viral precision platformer; >2,000 reviews had a 100% success rate in training. |
| 457420 | Surgeon Simulator VR: Meet The Medic | 533 rev, $0.00 (F2P), 2016, Bossa Studios | 0.882 | 1 | Old F2P tie-in from a known studio; free games with >400 reviews are overwhelmingly 1. |
| 250030 | Lilly Looking Through | 694 rev, 188 recs, Metacritic 71, 2013 | 0.838 | 1 | 2013 release + Metacritic score + huge bundle/key gap (694−188=506 non-store reviews). |
| 330990 | Demon Hunter: Chronicles from Beyond | 529 rev, 286 recs, playtime 158m, 2014, Artifex Mundi | 0.817 | 1 | 2014 Artifex Mundi title (frequently bundled), non-zero playtime, wide review-to-rec gap. |
| 788420 | Potion Explosion | 251 rev, 111 recs, $6.99, 2018, 0 playtime | 0.261 | 0 | Mid-tier review count without playtime or strong CCU; 200–300 review band is only 21% positive. |
| 1642170 | Dawn of the Monsters | 126 rev, 112 recs, $29.99, 2022, 0 CCU, 0 playtime | <0.07 | 0 | High price ($29.99), recent release, low reviews, minimal bundle gap, no active CCU/playtime. |
| 392120 | City Z | 28 rev, 0 recs, $3.99, 2016, playtime 247m | <0.07 | 0 | Despite non-zero playtime and 2016 release, only 28 total reviews puts it well below 50k owners. |
| 2601620 | Ungate | 23 rev, 0 recs, $9.99, 2023, 0 CCU, 0 playtime | <0.01 | 0 | Typical long-tail indie: recent release, negligible reviews, no CCU/playtime/Metacritic signals. |
| 3489150 | Meow | 0 rev, 0 recs, $2.99, 2025, 0 CCU, 0 playtime | <0.01 | 0 | Brand-new Feb 2025 release with zero reviews or engagement metrics. |

Overall, the 15 predicted 1s have a median of 694 reviews (min 231, max 60,306), median 11 languages, and median peak_ccu of 2, whereas the 85 predicted 0s have a median of 16 reviews, median 1 language, and median peak_ccu of 0.
