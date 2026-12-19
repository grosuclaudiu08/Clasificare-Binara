# Raport de proiect - Clasificarea binara
## Controlul calitatii intr-o fabrica inteligenta

### 1. Identificarea lucrarii

- Nume si prenume: Grosu Claudiu-Ionut
- Grupa: 331AB
- Cont Kaggle: claudiuionutgrosu

---

### 2. Analiza datelor si Preprocesarea datelor   

Problema urmareste anticiparea defectelor la controlul final al pieselor dintr-o fabrica pe baza masuratorilor din procesul de productie. Variabila tinta este coloana defect, cu valorile 0 pentru piesa conforma si 1 pentru piesa defecta.

Setul train.csv are 10.000 de observatii si 14 coloane, iar test.csv are 4.000 de observatii si 13 coloane, fara variabila tinta. Distributia claselor in train.csv este echilibrata: 5.089 piese conforme, adica 50,89%, si 4.911 piese defecte, adica 49,11%.

Trasaturile disponibile in setul de date sunt:
- o coloana id, care este doar un identificator unic al fiecarei piese;
- 10 variabile numerice masurate pe scari foarte diferite: temperatura_c, presiune_kpa, vibratii_mm_s, viteza_rpm, umiditate_pct, durata_ciclu_s, curent_motor_a, uzura_scula_um, temperatura_ambientala_c si consum_auxiliar_wh;
- 2 variabile categorice: material cu categoriile M1, M2, M3 si linie_productie cu L1, L2, L3, L4.

Dupa impartirea initiala a datelor, am analizat setul de antrenare local X_train si am observat doua aspecte principale:
- exista valori lipsa pe 5 coloane: presiune_kpa, umiditate_pct, material, vibratii_mm_s si temperatura_c, intre 54 si 83 de valori lipsa pe fiecare;
- verificand asimetria skewness, 7 coloane numerice sunt simetrice, dar 3 au asimetrie mare spre dreapta: vibratii_mm_s cu 2,70, consum_auxiliar_wh cu 2,37 si uzura_scula_um cu 1,87.

Pasii de preprocesare aplicati si motivatia lor:
1) Tratarea coloanei id: Am scos coloana id din antrenare si validare fiindca este doar un numar de ordine fara valoare predictiva, dar am pastrat id-urile din test.csv separat pentru fisierul submission.csv.
2) Selectia caracteristicilor: Am verificat importanta variabilelor cu un RandomForestClassifier antrenat doar pe X_train. S-a vazut ca 6 variabile numerice au importanta ridicata, intre 0,085 si 0,180, pe cand celelalte 4 coloane numerice, adica consum_auxiliar_wh, uzura_scula_um, curent_motor_a si temperatura_ambientala_c, scad toate la pragul mic de 0,048, fiind zgomot. Dintre cele categorice doar material conteaza, iar linie_productie are importanta foarte mica, sub 0,007. Am eliminat aceste 5 coloane irelevante si am pastrat cele 7 variabile utile.
3) Prelucrarea variabilelor numerice: Pe cele 6 coloane numerice pastrate am aplicat intai PowerTransformer cu metoda Yeo-Johnson pentru a corecta asimetria pronuntata de pe vibratii_mm_s si a aduce variabilele la acelasi ordin de marime. Apoi am completat valorile lipsa cu KNNImputer cu 15 vecini, care estimeaza lipsurile dupa cele mai apropiate 15 piese similare din antrenare, fiind mai precis decat media sau mediana. La final am aplicat StandardScaler pentru medie 0 si deviatie standard 1.
4) Codificarea variabilei categorice: Pe coloana material am inlocuit valorile lipsa cu cea mai frecventa categorie prin SimpleImputer si am aplicat OneHotEncoder cu eliminarea primei categorii M1 ca referinta, obtinand doua coloane binare: material_M2 si material_M3.

Evitarea scurgerii de informatie: Impartirea datelor in antrenare si validare a fost facuta chiar la inceput, inainte de orice analiza sau transformare. Toate etapele au fost incluse intr-un Pipeline cu ColumnTransformer, astfel incat transformarile se invata cu fit exclusiv pe partea de antrenare si apoi doar se aplica cu transform pe validare si pe test.

---

### 3. Metoda propusa

Deoarece relatia dintre masuratori si aparitia defectului este neliniara, in special prin interactiunea dintre temperatura si presiune, am testat mai intai un model SVM cu nucleu polinomial de gradul 3. Aceasta prima varianta a obtinut 95,39% pe X_train si scorul public 0,95833 pe Kaggle.

Analizand de ce modelul se plafona la aceasta valoare, am observat ca ridicarea celor 8 trasaturi preprocesate la gradul 3 creeaza 164 de termeni polinomiali, insa majoritatea sunt combinatii intre variabile fara legatura care adauga zgomot. Pentru a rezolva problema, am construit varianta finala in trei pasi:
1) Am generat termenii si interactiunile neliniare cu PolynomialFeatures de gradul 3, urmati de StandardScaler.
2) Am filtrat termenii inutili cu SelectFromModel folosind o Regresie Logistica cu penalizare L1 si C = 0,1, care duce la zero coeficientii combinatiilor irelevante.
3) Peste termenii selectati am antrenat un VotingClassifier cu votare soft format din doua modele: Support Vector Machine liniar cu estimare de probabilitati si Regresie Logistica cu C = 1,0. Am ales aceasta combinatie fiindca SVM cauta marginea maxima de separare intre clase, iar regresia logistica estimeaza bine probabilitatile pe termenii polinomiali pastrati.

Stabilirea hiperparametrilor s-a facut cu GridSearchCV prin validare incrucisata stratificata in 5 pliuri aplicata doar pe X_train, testand:
- gradul polinomial degree: 2 si 3;
- pragul de selectie threshold din SelectFromModel: mean, 1.25*mean si 1.5*mean;
- parametrul de regularizare C pentru SVM: 0,5 si 1,0.

Validarea a ales configuratia optima: degree = 3, threshold = 1.5*mean, care pastreaza cei mai importanti 10 termeni din 164, si C = 1,0 pentru SVM, crescand media pe X_train la 96,46%.

---

### 4. Validarea si rezultatele

Am evaluat solutia folosind metrica accuracy, atat pe o impartire stratificata 80% antrenare cu 8.000 de piese si 20% validare cu 2.000 de piese, cat si prin validare incrucisata stratificata in 5 pliuri cu StratifiedKFold si random_state = 42.

Rezultatele obtinute:
- Pe impartirea 80% / 20%: acuratete pe antrenare 96,36% si acuratete pe validare 95,60%.
- Pe validarea incrucisata 5-Fold CV: medie pe antrenare 96,30% +/- 0,08% si medie pe validare 96,28% +/- 0,19%, cu scoruri pe pliuri intre 95,95% si 96,45%.
- Scorul public Kaggle pe trimiterea finala: 0,96166, adica 96,17%.

Matricea de confuzie pe setul de validare de 2.000 de piese:

| Clasa reala \ Clasa prezisa | Prezis 0 - Conforma | Prezis 1 - Defecta | Total real |
| :--- | :---: | :---: | :---: |
| Real 0 - Conforma | 972 (TN) | 46 (FP) | 1.018 |
| Real 1 - Defecta | 42 (FN) | 940 (TP) | 982 |
| Total prezis | 1.014 | 986 | 2.000 |

Interpretarea erorilor: Din cele 2.000 de piese evaluate pe validare, modelul clasifica corect 1.912 piese si greseste 88, adica 4,40%. Cele 46 de erori False Positive sunt alarme false, adica piese conforme clasificate ca defecte, care ar duce la verificari suplimentare. Cele 42 de erori False Negative sunt piese defecte clasificate ca bune, eroare mai costisitoare in practica deoarece o piesa neconforma trece de control. Valori apropiate intre FP si FN arata o clasificare echilibrata.

Analiza suprainvatarii si comparatia cu Kaggle: In validarea incrucisata cu 5 pliuri, acuratetea medie pe antrenare de 96,30% si cea pe validare de 96,28% sunt practic egale, cu o variatie mica intre pliuri de +/- 0,19%, confirmand ca modelul nu sufera de suprainvatare. Scorul public Kaggle de 0,96166 este foarte apropiat de media validarii locale de 96,28%; mica diferenta de 0,11% apare normal fiindca scorul public este calculat pe doar 30% din test, adica 1.200 de piese. Pentru generarea submission.csv, pipeline-ul a fost antrenat pe toate cele 10.000 de observatii din train.csv.

Tabel de sinteza a rezultatelor:

| Evaluare | Accuracy / observatii |
| Antrenare | 96,36% pe split 80% / 96,30% +/- 0,08% pe 5-Fold CV |
| Validare locala | 95,60% pe split 20% / 96,28% +/- 0,19% pe 5-Fold CV |
| Kaggle - public, trimiterea finala | 0,96166 - crescut de la 0,95833 cu SVM simplu |

---

### 5. Concluzii si reproductibilitate

- Ce a functionat cel mai bine: Eliminarea celor 5 coloane de zgomot, aplicarea transformarii Yeo-Johnson inainte de imputarea cu KNNImputer si filtrarea termenilor polinomiali de grad 3 cu regularizare L1, pastrand doar cei 10 termeni relevanti din 164 inainte de ansamblul dintre SVM si Regresia Logistica. Acesti pasi au urcat scorul pe Kaggle de la 0,95833 la 0,96166 fara suprainvatare.
- Dificultati intalnite: Prezenta simultana a valorilor lipsa pe 5 coloane, asimetria puternica de pe vibratii_mm_s si faptul ca variabile precum temperatura si presiunea devin relevante abia prin interactiunea lor neliniara, nu analizate separat.
- Limitele solutiei: Atunci cand lipsesc masuratori pe variabile necorelate cu restul coloanelor, imputarea ofera doar o aproximare medie si afecteaza termenii de interactiune; de asemenea, pragul standard de decizie de 0,5 trateaza cu acelasi cost erorile FP si FN.
- Posibila imbunatatire: Scaderea usoara a pragului de probabilitate pentru clasa defecta spre 0,45 intr-o linie de productie reala, pentru a reduce numarul de piese defecte scapate la control.
- Reproductibilitate: Toate experimentele si rezultatele din fisierul solutie_clasificare.py sunt reproductibile prin fixarea parametrului random_state = 42 in toate etapele.

Surse consultate:
1. Documentatia oficiala scikit-learn pentru modulele Pipeline, ColumnTransformer, PowerTransformer, KNNImputer, PolynomialFeatures, SelectFromModel, SVC si LogisticRegression.
2. Documentatia bibliotecilor pandas si numpy pentru analiza si prelucrarea datelor tabelare.
3. Suportul de curs si materialele de laborator la disciplina Tehnici de Inteligenta Artificiala.
4. Instrumente AI - folosite ca suport pentru aprofundarea pasilor de preprocesare, clarificarea sintaxei unor functii din scikit-learn si depanarea codului, testarea si redactarea raportului fiind facute personal.
