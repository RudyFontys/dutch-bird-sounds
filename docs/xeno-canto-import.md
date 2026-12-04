# Dataset downloaden en aanpassen

[download.py](../download.py) bereidt de audio voor het
[notebook](../vogelgeluiden_baseline_v1.ipynb) voor. Het downloadt opnamen uit
Xeno-canto, maakt uniforme WAV-clips en schrijft `vogel_dataset_v1/dataset_v1.csv`.
De conversie van WAV naar spectrogram gebeurt vervolgens in het notebook.

## Huidige dataset

Het script staat ingesteld op `AANTAL_PER_SOORT = 150`: maximaal 750 opnamen
voor de volgende vijf soorten. De huidige CSV bevat daadwerkelijk 750 rijen.

| Label-ID | Nederlandse naam | Wetenschappelijke naam |
| --- | --- | --- |
| 0 | Merel | Turdus merula |
| 1 | Roodborst | Erithacus rubecula |
| 2 | Koolmees | Parus major |
| 3 | Vink | Fringilla coelebs |
| 4 | Huismus | Passer domesticus |

De zoekopdracht in het script filtert op soort, vogels en kwaliteit A.
Er is geen filter op uitsluitend zang: ook andere geluidstypen, zoals roep,
kunnen voorkomen. Het geluidstype wordt in de kolom `type_geluid` bewaard.
Als onvoldoende bruikbare opnamen beschikbaar zijn, meldt het script dat het
doelaantal niet is gehaald.

## Een dataset voorbereiden

Voor de bestaande WAV-clips en CSV kun je direct het notebook uitvoeren.
Gebruik de onderstaande stappen als je de dataset opnieuw wilt opbouwen.

1. Open een terminal in de projectmap en activeer de Python-omgeving:

   ```bash
   source /home/rudy/.venvs/fontys-ml/bin/activate
   ```

2. Installeer zo nodig de notebookpakketten en de extra downloadafhankelijkheid:

   ```bash
   python -m pip install -r requirements-notebook.txt
   python -m pip install requests
   ```

3. Configureer je eigen Xeno-canto API-sleutel bij `API_KEY` in `download.py`.
   Controleer daar ook `AANTAL_PER_SOORT`, `TARGET_SR` en `CLIP_DUUR`.
4. Voer het script uit:

   ```bash
   python download.py
   ```

5. Open het notebook, selecteer dezelfde Python-omgeving en kies
   **Restart Kernel and Run All Cells**. `convert.py` is niet meer nodig.

Het script bouwt de CSV opnieuw op en kan bestaande WAV-clips overschrijven.
Het is geen bewerking die alleen nieuwe CSV-rijen toevoegt. Bewaar een eerdere
CSV, dataset of resultaatmap apart als je die als onderzoeksversie nodig hebt.

## Wat doet download.py met de audio?

Per geselecteerde opname doorloopt het script deze stappen:

1. Slaat de oorspronkelijke download op in `vogel_dataset_v1/raw_mp3/`, tenzij
   het bijbehorende bestand daar al bestaat.
2. Leest de audio, zet deze om naar mono en resamplet naar 22.050 Hz.
3. Zoekt bij een langere opname naar een energierijk fragment van vier seconden,
   met kandidaatvensters op stappen van een halve seconde. Een kortere opname
   wordt met stilte aangevuld tot vier seconden.
4. Normaliseert de amplitude en bewaart de clip als WAV in een submap per soort
   onder `vogel_dataset_v1/clips_wav/`.
5. Neemt de clip en de bijbehorende gegevens op in `dataset_v1.csv`.

Het script schrijft de kolommen `xc_id`, `label_id`, `klasse`, `bestandspad`,
`sample_rate`, `duur_sec`, `kwaliteit` en `type_geluid`. De paden zijn relatief
aan de projectmap. `xc_id` identificeert de oorspronkelijke opname; iedere rij
vertegenwoordigt in deze dataset één clip met één hoofdlabel.

## Samples toevoegen, vervangen of uitsluiten

De CSV bepaalt welke bestanden het notebook gebruikt. Er kunnen WAV-bestanden
in de map staan die niet in de CSV voorkomen; die doen niet mee.

- **Toevoegen:** plaats een voorbereide WAV-clip bij de juiste soort en voeg een
  CSV-rij toe met een unieke `xc_id`, het juiste label en het juiste bestandspad.
- **Vervangen:** vervang de clip en werk zo nodig de rij bij. Bij een andere
  bronopname moet ook de `xc_id` overeenkomen met die nieuwe opname.
- **Uitsluiten:** verwijder de CSV-rij. Verwijder de bijbehorende WAV alleen als
  je die ook niet meer wilt bewaren; laat geen CSV-rij naar een verwijderd bestand wijzen.

Het notebook verwacht standaard vier seconden audio op 22.050 Hz. Afwijkende
clips moeten eerst worden voorbereid. Het controleert unieke ID's, de vijf
labelkoppelingen, geldige audio en minstens vijf unieke spectrogrammen per soort
voor de verdeling in vijf groepen.

`OPNAMEN_PER_SOORT = None` laat het notebook de aantallen uit de CSV volgen.
Met bijvoorbeeld `150` kun je een vast aantal per soort afdwingen. Na iedere
wijziging voer je alle cellen opnieuw uit. De verdeling en resultaten worden dan
opnieuw berekend; meer of andere samples kunnen ook de verdeling veranderen.

Een zesde soort toevoegen vraagt meer aanpassingen dan alleen een extra regel in
`SOORTEN`: ook de labelcontrole, soortnamen, illustraties en evaluatie in het
notebook zijn nu op vijf soorten ingericht.

## Welke bestanden zijn nodig?

Bewaar `dataset_v1.csv` en de WAV-bestanden waarnaar `bestandspad` verwijst.
Het notebook heeft de originele MP3's niet nodig. De map `raw_mp3/` is opgeruimd;
als je later andere fragmenten uit de langere opnamen wilt knippen, moet je de
bronopnamen opnieuw downloaden. Een nieuwe run van `download.py` maakt deze map
weer aan en bewaart de downloads daar opnieuw.

De map `spectrograms_npy/` is eveneens opgeruimd. Het notebook berekent zijn
spectrogrammen per sample en slaat ze niet als bestanden op. De huidige CSV
heeft daarom geen kolom `spec_pad` nodig.

## Eerste versie en verdere ontwikkeling

De eerste dataset bevatte 25 opnamen per soort, 125 in totaal. Daarna is de
selectie uitgebreid naar 75 en vervolgens 150 opnamen per soort, oftewel 375
en 750 samples. Oude voorbeelden met 25 opnamen beschrijven die eerste versie.

In de eerste werkwijze volgde na het downloaden een losse run van `convert.py`.
Dat script maakte `.npy`-bestanden en voegde hun paden toe aan de CSV. Die stap
is inmiddels verplaatst naar het notebook. Zie
[WAV-clips omzetten naar spectrogrammen](wav-spectogram-omzetten.md) voor de
huidige conversie en de uitleg van de historische aanpak.
