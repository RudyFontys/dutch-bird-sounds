# dutch-bird-sounds

Dit is een Fontys schoolproject met AI en het herkennen van Nederlandstalige vogels.

![banner](https://github.com/RudyFontys/dutch-bird-sounds/blob/main/banner.png)

## Huidige status:

1. /docs/xeno-canto-import.md - Uitleg over het importeren uit Xeno Canto 
2. /docs/wav-spectogram-omzetten.md - uitleg over conversie tijdens het uitvoeren van het notebook en de vroegere conversie naar bestanden
3. download.py - Python download code voor 750 samples van Xeno Canto
4. convert.py - Optioneel oud exportscript voor spectrogrambestanden; niet nodig voor het notebook
5. vogel_dataset_v1 - De dataset met 750 samples in de CSV en bijbehorende WAV-clips
6. [vogelgeluiden_baseline_v1.ipynb](vogelgeluiden_baseline_v1.ipynb) - Een eenvoudig CNN voor vijf vogelsoorten, met Nederlandse uitleg en evaluatie

## Eerste notebook gebruiken

Open `vogelgeluiden_baseline_v1.ipynb` vanuit deze projectmap in Jupyter of VSCodium.
Selecteer de kernel **Python (fontys-ml)** (`/home/rudy/.venvs/fontys-ml/bin/python`)
en voer alle cellen van boven naar beneden uit. De benodigde pakketten zijn in deze
omgeving aanwezig. Voor een nieuwe Python-omgeving: `python -m pip install -r requirements-notebook.txt`;
selecteer daarna die omgeving als notebookkernel.

Het notebook maakt met librosa per opgevraagde sample een log-Mel-spectrogram uit
de WAV en traint een klein CNN vanaf nul, zonder augmentatie. De spectrogrammen
worden niet als `.npy` opgeslagen of vooraf als volledige dataset in het geheugen
geladen. De conversie gebeurt opnieuw bij elke epoch en kost daardoor extra rekentijd.
Vooraf berekent het notebook één keer de hashes om exact gelijke spectrogrammen
bij elkaar te houden in de trainings-, validatie- en testset.

De huidige dataset bevat 150 opnamen per soort (750 in totaal). De verdeling richt
zich op 60% training, 20% validatie en 20% test: circa 450, 150 en 150 opnamen.
Het aantal opnamen volgt uit de CSV; met `OPNAMEN_PER_SOORT` kun je optioneel een
vast aantal per soort afdwingen. Werk bij datasetwijzigingen de WAV-clips en
`dataset_v1.csv` bij en voer daarna alle cellen opnieuw uit. De conversie-instellingen
staan bovenaan het notebook. Een kolom `spec_pad` is niet meer nodig.

Bewaar `vogel_dataset_v1/clips_wav/` en `vogel_dataset_v1/dataset_v1.csv`.
De mappen `vogel_dataset_v1/spectrograms_npy/` en `vogel_dataset_v1/raw_mp3/`
zijn voor het notebook niet nodig en zijn opgeruimd. Om later andere fragmenten
uit de oorspronkelijke langere opnamen te knippen, moet je die opnamen opnieuw
downloaden. `download.py` maakt de MP3-map weer aan; `convert.py` maakt bij gebruik
weer spectrogrambestanden aan.

De uitvoer bevat leercurves, accuracy, precision/recall/F1 per soort, macro-F1,
een confusion matrix en beluisterbare foutanalyse. Modelgewichten, instellingen,
dataverdeling, CSV-tabellen en grafieken staan in
`resultaten/vogelgeluiden_baseline_v1/`. Opnieuw uitvoeren vervangt deze resultaten.

R. bouland
