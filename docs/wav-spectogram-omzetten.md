# WAV-clips omzetten naar spectrogrammen

Het [notebook](../vogelgeluiden_baseline_v1.ipynb) maakt tijdens het uitvoeren
per sample een spectrogram uit de WAV-audio. Dit document beschrijft die huidige
werkwijze en legt daarna uit hoe de losse conversie in de eerste versie werkte.

## Wat is een log-Mel-spectrogram?

Een WAV-bestand bevat een geluidsgolf. Een spectrogram beschrijft hoe de energie
in verschillende frequentiebanden verandert in de tijd. De Mel-banden geven een
indeling van frequenties die aansluit bij de menselijke waarneming; de
logaritmische schaal maakt verschillen in energie beter hanteerbaar.

Het CNN krijgt een tweedimensionale array met getallen. De kleuren in de grafieken
zijn alleen een manier om die getallen zichtbaar te maken. Het model gebruikt
de vogelillustraties in het notebook niet als invoer.

## De huidige conversie, stap voor stap

De functie `maak_spectrogram(bestandspad)` in stap 3 van het notebook:

1. Leest één WAV-clip met librosa en maakt de audio mono.
2. Controleert de sample rate, het aantal audiosamples en de geldigheid van de waarden.
3. Berekent een Mel-spectrogram met de ingestelde FFT-venstergrootte en stapgrootte.
4. Zet de energie om naar decibels, met de maximale energie als referentie.
5. Normaliseert het fragment naar waarden tussen 0 en 1 en zet het om naar `float32`.
6. Controleert de vorm en waarden en geeft de array terug, zonder een bestand te schrijven.

De normalisatie gebeurt per fragment. Daardoor zijn de kleuren en getallen
geen maat om de absolute geluidssterkte van verschillende opnamen te vergelijken.

## Instellingen

Deze waarden staan bovenaan het notebook:

| Instelling | Standaard | Betekenis |
| --- | --- | --- |
| `SAMPLE_RATE` | `22050` | Verwachte sample rate van de WAV in Hz. |
| `CLIPDUUR_SEC` | `4` | Verwachte lengte van de WAV in seconden. |
| `N_MELS` | `128` | Aantal Mel-frequentiebanden. |
| `N_FFT` | `2048` | Aantal audiosamples per FFT-venster. |
| `HOP_LENGTH` | `512` | Stap tussen opeenvolgende vensters, in audiosamples. |

Met deze instellingen heeft een spectrogram **128 × 173** waarden.
`VogelDataset` voegt één kanaaldimensie toe: `(1, 128, 173)` per sample.
De DataLoader voegt maximaal 16 samples samen in een batch.

De WAV-voorbewerking blijft in `download.py`: resamplen, een fragment selecteren
en de audio normaliseren. `maak_spectrogram` stopt bij een afwijkende sample rate
of cliplengte. Alleen `SAMPLE_RATE` of `CLIPDUUR_SEC` wijzigen past de bestaande
WAV-bestanden dus niet aan; daarvoor moet ook de audiovoorbewerking worden aangepast.

## Wanneer vindt de conversie plaats?

Eerst doorloopt het notebook alle geselecteerde WAV-clips één keer. Het berekent
per clip een spectrogram en een SHA256-hash van de getallen. Alleen de hashes
worden bewaard; de spectrogrammen worden niet als volledige dataset verzameld.
Deze controle herkent exact gelijke spectrogrammen en houdt ze bij de verdeling
in dezelfde set. Het is geen controle op bijna gelijke opnamen of opnamen uit
dezelfde sessie.

Tijdens training, validatie en test vraagt de DataLoader samples op bij
`VogelDataset.__getitem__`. Die roept `maak_spectrogram` aan, maakt een tensor
en geeft het label mee. De grafieken en foutanalyse gebruiken dezelfde
conversiefunctie om hun voorbeelden te tonen.

Een sample wordt bij een volgende epoch opnieuw geconverteerd. Er is geen
spectrogramcache op schijf of voor de hele dataset in het geheugen. Dit bespaart
opslagruimte en maakt vooraf opnieuw converteren overbodig, maar kost extra
rekentijd bij het trainen.

## Werken met een gewijzigde dataset

De selectie volgt uit `vogel_dataset_v1/dataset_v1.csv`. De kolom `bestandspad`
verwijst naar de WAV, relatief aan de projectmap. `spec_pad` is niet meer nodig;
het notebook negeert die kolom als een oudere CSV deze nog bevat.

Werk de WAV-bestanden en CSV bij zoals beschreven in
[Dataset downloaden en aanpassen](xeno-canto-import.md). Kies daarna
**Restart Kernel and Run All Cells**. Zo horen de hashes, verdeling, training en
resultaten bij dezelfde gegevens en instellingen. Wijzig de audio niet tijdens
een lopende run.

## Eerste versie: losse conversie met convert.py

In de eerste versie werd [convert.py](../convert.py) na `download.py` uitgevoerd.
Dat script berekende de log-Mel-spectrogrammen vooraf en sloeg elk resultaat op
als `.npy` in `vogel_dataset_v1/spectrograms_npy/`. Het voegde `spec_pad` toe aan
de CSV. De toenmalige notebookcode laadde deze bestanden met `np.load` en bouwde
daarvan de invoer voor het model op.

De huidige functie gebruikt dezelfde conversiestappen en standaardinstellingen,
maar geeft het resultaat direct aan de aanvrager. De aparte conversiestap en
het opslaan en teruglezen van `.npy`-bestanden zijn vervallen. Het oude script
blijft beschikbaar om de eerdere aanpak terug te kunnen vinden of expliciet
spectrogrambestanden te exporteren. Het uitvoeren ervan maakt de verwijderde
spectrogrammap en de kolom `spec_pad` opnieuw aan.

## Overfitting en het vervolgonderzoek

Overfitting betekent dat een model patronen leert die te specifiek zijn voor de
trainingsset en minder goed werken op andere opnamen. Een dalende trainingsloss
terwijl de validatieloss stijgt, kan daarop wijzen. Daarom houdt het notebook
training, validatie en test apart en kiest het de epoch op basis van validatieloss.

In het plan van aanpak is data-augmentatie gekozen als volgende onderzoeksstap.
Denk aan het maskeren van stukjes van een spectrogram met SpecAugment. Dat is nog
niet ingebouwd: de huidige baseline gebruikt steeds de ongewijzigde WAV-clips.
De conversie in het notebook maakt experimenten hiermee eenvoudiger, maar voert
zelf geen augmentatie uit. Andere mogelijke vervolgstappen zijn dropout of
transfer learning, afhankelijk van de onderzoeksresultaten.
