# dutch-bird-sounds

Een Fontys-schoolproject over het herkennen van Nederlandse vogelsoorten met AI.
Een eenvoudig convolutioneel neuraal netwerk (CNN) leert vijf soorten herkennen
op basis van korte geluidsfragmenten: merel, roodborst, koolmees, vink en huismus.

![banner](banner.png)

## Huidige werkwijze

De dataset bevat **750 opnamen: 150 per vogelsoort**. De geselecteerde opnamen
staan in `vogel_dataset_v1/dataset_v1.csv`; de audio staat in `clips_wav/`.
Elke WAV-clip duurt vier seconden en heeft een sample rate van 22.050 Hz.

De verwerking bestaat uit twee stappen:

1. **Dataset voorbereiden met [download.py](download.py).** Het script downloadt
   opnamen, maakt uniforme WAV-clips en schrijft de bijbehorende CSV.
   Deze stap is alleen nodig om een dataset te maken of opnieuw op te bouwen.
2. **Het [notebook](vogelgeluiden_baseline_v1.ipynb) uitvoeren.** Het notebook leest
   de CSV, controleert de audio en verdeelt de opnamen over training, validatie
   en test. Tijdens het uitvoeren maakt het per opgevraagde sample een
   log-Mel-spectrogram uit de WAV. Daarmee wordt het CNN getraind en geëvalueerd.

Er is **geen losse conversiestap met `convert.py` meer nodig**. Spectrogrammen
worden tijdelijk in het geheugen berekend en niet als `.npy` opgeslagen.
De DataLoader bundelt de samples in batches. Bij elke epoch wordt de conversie
opnieuw uitgevoerd: dat bespaart opslagruimte en kost extra rekentijd.

## Het notebook gebruiken

1. Open [vogelgeluiden_baseline_v1.ipynb](vogelgeluiden_baseline_v1.ipynb) vanuit
   deze projectmap in Jupyter of VSCodium.
2. Selecteer de Python-omgeving `fontys-ml`
   (`/home/rudy/.venvs/fontys-ml/bin/python`). Installeer bij een nieuwe omgeving
   de pakketten met `python -m pip install -r requirements-notebook.txt`.
3. Kies **Restart Kernel and Run All Cells**.

Voor een bestaande dataset hoef je `download.py` niet opnieuw uit te voeren.
Het notebook leest de WAV-clips en de CSV zonder deze te wijzigen.

De baseline traint vanaf nul, zonder augmentatie, met 30 epochs, batches van 16
samples en een learning rate van 0,001. De verdeling is ongeveer **60% training,
20% validatie en 20% test**: bij 750 opnamen circa 450, 150 en 150 samples.
Vooraf worden alle spectrogrammen één keer berekend voor de duplicaatcontrole;
alleen hun hashes worden bewaard. Exact gelijke spectrogrammen blijven in dezelfde
set, zodat ze niet tegelijk in de trainings- en testset terechtkomen.

## Dataset of conversie aanpassen

De CSV bepaalt welke opnamen meedoen. Voeg een WAV-clip én een bijbehorende CSV-rij
toe om een sample toe te voegen. Verwijder de rij om een sample uit te sluiten;
alleen extra bestanden in een map plaatsen verandert de selectie niet.

Het notebook volgt standaard het aantal rijen in de CSV
(`OPNAMEN_PER_SOORT = None`). Met bijvoorbeeld `150` kun je optioneel een vast
aantal per soort afdwingen. De vijf soorten en hun label-ID's blijven vastgelegd.

De instellingen voor de spectrogrammen staan bovenaan het notebook. Na wijzigingen
in de CSV, audio of instellingen voer je **alle cellen opnieuw uit**, inclusief
de controle en verdeling. Het notebook verwacht WAV-clips met de ingestelde
sample rate en lengte; het knipt of resamplet afwijkende clips niet automatisch.

Meer uitleg staat in [Dataset downloaden en aanpassen](docs/xeno-canto-import.md)
en [Conversie in het notebook](docs/wav-spectogram-omzetten.md).

## Eerste versie: losse conversie

In de eerste versie was de volgorde: `download.py` → `convert.py` → notebook.
`convert.py` zette de WAV-clips vooraf om naar `.npy`-bestanden in
`vogel_dataset_v1/spectrograms_npy/` en voegde de kolom `spec_pad` toe aan de CSV.
Het notebook las vervolgens die opgeslagen spectrogrammen.

De dataset is tijdens de ontwikkeling uitgebreid van 125 naar 375 en daarna
naar 750 samples. In de huidige werkwijze is de spectrogramconversie onderdeel
van het notebook. [convert.py](convert.py) blijft als historisch exportscript
beschikbaar, maar hoort niet meer bij de stappen om de baseline uit te voeren.

## Bestanden en opslag

| Bestand of map | Functie in de huidige werkwijze |
| --- | --- |
| `vogel_dataset_v1/dataset_v1.csv` | Selectie van opnamen, labels en paden naar WAV-clips; bewaren. |
| `vogel_dataset_v1/clips_wav/` | Audio voor conversie, training en beluisteren; bewaren. |
| `afbeeldingen/notebook/` | Vogelillustraties die het notebook toont; bewaren. |
| `vogel_dataset_v1/spectrograms_npy/` | Oude spectrogramopslag; verwijderd en niet meer nodig. |
| `vogel_dataset_v1/raw_mp3/` | Oorspronkelijke langere opnamen; verwijderd en niet nodig voor het notebook. |
| `resultaten/vogelgeluiden_baseline_v1/` | Modelgewichten, instellingen, dataverdeling, scores en grafieken. |

Ook de oude kolom `spec_pad` is uit de dataset-CSV verwijderd. Om later andere
fragmenten uit de langere bronopnamen te knippen, moeten die opnamen opnieuw
worden gedownload. `download.py` maakt de MP3-map weer aan. Een handmatige run
van het historische `convert.py` maakt de spectrogrammap en `spec_pad` weer aan.

## Resultaten en vervolgstappen

Het notebook toont leercurves, accuracy, precision, recall en F1 per soort,
macro-F1, een confusion matrix en beluisterbare voorbeelden van voorspellingen.
De modelgewichten van de epoch met de laagste validatieloss worden bewaard.
Pas daarna wordt het gekozen model op de testset beoordeeld.

Resultaten worden opgeslagen in `resultaten/vogelgeluiden_baseline_v1/`.
**Een nieuwe volledige run overschrijft de resultaten in die map.** Een wijziging
in de dataset of code werkt oude resultaten niet vanzelf bij.

Augmentatie is een volgende onderzoeksstap en is nog niet toegepast in deze
baseline. Vergelijk zo'n experiment bij voorkeur met dezelfde dataset en
vastgelegde verdeling, zodat de invloed van de wijziging te beoordelen is.

R. Bouland
