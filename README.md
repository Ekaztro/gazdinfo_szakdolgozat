# gazdinfo_szakdolgozat
Tartalmi összefoglaló:

•	A téma megnevezése:

A TCGplayer weboldaláról gyűjtött One Piece Card Game kártyaadatok feldolgozása és gépi tanulási módszerekkel történő felhasználása a piaci árak előrejelzésére.

•	A megadott feladat megfogalmazása:

Python-alapú scraper készítése a TCGplayer weboldaláról a One Piece Card Game kártyaadatainak és piaci árainak összegyűjtésére. Az adatok tisztítása és előkészítése után regressziós modellek létrehozása, összehasonlítása és hangolása, majd teljesítményük értékelése és tesztelése frissen gyűjtött adatokon.

•	A megoldási mód:

A fejlesztés során Python segítségével automatizált adatgyűjtést végeztem a TCGplayer API-ján keresztül. Az összegyűjtött adatokat feldolgoztam, megtisztítottam és előkészítettem a gépi tanulási modellek számára. Ezután különböző regressziós algoritmusokat vizsgáltam, hangoltam azok hiperparamétereit, majd a legjobb modelleket frissen gyűjtött adatokon is teszteltem.

•	Alkalmazott eszközök, módszerek:

PyCharm, Python, Requests, Pandas, NumPy, Matplotlib, scikit-learn, XGBoost, LightGBM, CSV, API-hívások, web scraping, adattisztítás, adatfeldolgozás, regressziós algoritmusok, hiperparaméter-hangolás, tanító- és teszthalmaz, MAE hibamutató.

•	Elért eredmények:

Elkészült egy automatizált adatgyűjtő és adatfeldolgozó rendszer, valamint nyolc regressziós algoritmus összehasonlítása és hangolása. A LOW árkategóriában a Random Forest, a MID kategóriában az AdaBoost bizonyult a legjobbnak. A kiválasztott modelleket októberben gyűjtött új adatokon is teszteltem, ahol a korábbi eredményekhez hasonló hibaszintet értek el.

