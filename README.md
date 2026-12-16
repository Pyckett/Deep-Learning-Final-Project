# Deep-Learning-Final-Project

Team Perceptrons trail-cam project: a multi-model deep learning system (CNN, NLP, GAN, Autoencoder) built on a subset of the iWildCam 2022 camera-trap dataset.

## Team and components

| Component | Owner | Notebook | Status |
|---|---|---|---|
| Autoencoder (denoising + latent codes) | Martin Lam | `Notebooks/autoencoder.ipynb` | done |
| CNN (species classification) | Drew Pickett | `Notebooks/CNN.ipynb` | done |
| NLP (LSTM / Transformer) | Julian Smith | `Notebooks/julien_NLP-annotationcsv.ipynb` and `Notebooks/julien_NLP-modelbuilding.ipynb` | done |
| GAN (image generation) | Joe Klinck | `Notebooks/gan.ipynb` | done |

## Repository layout

```
Data/            dataset (see "Get the data")
Notebooks/       one notebook per component
models/          saved trained models (models/autoencoder/ ...)
outputs/         plots, metrics and sample outputs (outputs/autoencoder/ ...)
AI_usage.md      how AI was used (one shared file for the team)
requirements.yml conda environment
```

## 1. Set up the environment

You need [Anaconda or Miniconda](https://docs.conda.io/en/latest/miniconda.html).

```bash
git clone <this repo's URL>
cd Deep-Learning-Final-Project
conda env create -f requirements.yml
conda activate Deep-Learning-Final-Project
```

## 2. Get the data

The dataset is the team's iWildCam subset (about 7,000 images, 10 species plus "empty"). Locally, the notebook expects these files in the repo's `Data/` folder:

```
Data/images_256/   the photos (committed by the team)
Data/labels.csv    label, train/val/test split, burst id, camera location
```

Do not commit the other large raw dataset files (the zip and the detection and test JSON files). On Colab, the shared `iwildcam_subset.zip` is copied and unzipped by the notebook's setup cell instead (see below).

Use the `split` column in `labels.csv` so everyone trains and tests on the same images.

## 3. Run each model individually

Open the notebook and choose **Run all**. Each notebook saves its results to `outputs/<component>/` and `models/<component>/`.

```bash
jupyter notebook Notebooks/autoencoder.ipynb
```

**Autoencoder** (`Notebooks/autoencoder.ipynb`)
- Trains a convolutional autoencoder to remove noise from 64x64 photos, compares latent sizes (16 / 64 / 256), and evaluates against the clean originals on the test split.
- Takes about 10-20 minutes on a laptop CPU (a few minutes on a Colab GPU).
- Produces in `outputs/autoencoder/`: `metrics.json`, `reconstructions.png`, `training_curve.png`, `latent_size_experiment.png`, `error_distribution.png`, and the latent codes `latents_empty.npy` / `latents_animal.npy`. The trained model is saved to `models/autoencoder/autoencoder.keras` (about 50 MB, so do not commit it; running the notebook re-creates it).
- The notebook also contains the autoencoder's report section (architecture, experiments, results, Part 5 answers).

**GAN** (`Notebooks/gan.ipynb`)
- Trains a DCGAN that generates 64x64 trail-camera animal images from 6,193 animal crops cut from the photos using the MegaDetector boxes in `detections.csv`, runs 8 hyperparameter experiments (noise size, label smoothing, discriminator batch norm and dropout, deeper generator, species-conditional GAN), then trains the final model for 200 epochs.
- Takes about 10-15 minutes on an NVIDIA L40S GPU (PSU's ORCA cluster). On a Colab T4 the notebook uses shorter defaults (30 epochs per experiment, 5 experiments, 150 final epochs).
- Produces in `outputs/gan/`: `plots/` (loss and discriminator-accuracy curves, training progression, final sample grid, nearest-neighbour check, experiment comparison and `experiment_summary.csv`), `grids/` (sample grids saved at intervals), `generated/` (images made on demand), and `final_training_summary.txt`. The trained generator is saved to `outputs/gan/models/final_generator.keras`.
- Data: locally it reads `Data/iwildcam_subset/` (`images_256/`, `labels.csv`, `detections.csv`); on Colab it unzips `iwildcam_subset.zip` from `MyDrive/DL-Final-Project/`. To run on ORCA: `bash scripts/orca_setup.sh` once, then `sbatch scripts/orca_gan_job.sh`.
- The notebook also contains the GAN's report section (architecture, experiment notes, evaluation, summary).
  
**CNN** (`Notebooks/cnn.ipynb`)
- I created a CNN model for species classification using our trail cam image data set and the image_annotations.json file for classification labels. The user can run the model and then test it themselves to see the models predictions vs actual species classifications. The model performed well and produced an accuracy of 93% and a test loss of 0.28.
  
 **NLP** (`Notebooks/julien_NLP-annotationcsv.ipynb` and `Notebooks/julien_NLP-modelbuilding.ipynb`)
  **NLP** (`Notebooks/julien_NLP-annotationcsv.ipynb` and `Notebooks/julien_NLP-modelbuilding.ipynb`) 
 - Annotations.ipynbbuilds textual captions for the dataset. I accomplished this by first building a dictionary representing relevant attributes that were common among a handful of photos. (vegetation, lighting, animal count, environment, etc).  Then using a function I displayed the image to be able to manually label captions  based on what I saw combining user input and saving the results of each annotated image to a csv.
 - Modelbuilding.ipynb primarily focuses on data preprocessing, model creation / compilation and evaluation, although defining how captions are generated is finalized at the very start of the notebook.
 -  This is done by  defining 11 seperate dictionaries, (sky_dict, env_dict, etc)  with the key being the value I had manually selected in annotations.ipynb, and the corresponding value being a predefined sentence such as "The sky is visible.". I then created a generate_caption function which takes in a image and assigns all of  options I had selected before joining it as a sentence to be returned.
 -  For data preprocessing, I defined a start and stop token to indicate when the LSTM model should start generating and stop generating words.
 -  A vectorizer was then implemented to define how captions are generated, along with establishing the vocabulary of possible words, and converting text into numeric token IDs. 
 -  Then, images were preprocessed using a function which resized the image, normalized pixel values, and created a array representing the numeric pixel color values of the image. 
 - I used a pretrained base (MobileNetV2), passing in the resized image, using imagenet as its weights and froze training.
 - After Instantiating the LSTM along with its initial and hidden states, tokens are then converted to meaningful vector embeddings.
 - The model then takes in both the text input (vector embeddings) along with image input to rely on text input to form coherent sentences, while relying on image input to accurately describe what is shown in the image. 

### Running on Google Colab
Add the shared zip to your Drive (Organize > Add shortcut > My Drive), choose **Runtime > Change runtime type > GPU**, and run the setup cell at the top of the notebook. It copies the data to Colab's local disk and unzips it. If the shared item is a folder instead of a zip, copy it to `/content/data/` with `!cp -r`.

## 4. Run the full system

Run each notebook codes cells top to bottom.

## Documentation

- `AI_usage.md`: how AI tools were used (one shared file for the team).
- Each notebook contains its own component report.
- Slide Deck: https://docs.google.com/presentation/d/1fhG0DBvWLUmg3v_dy--ho8FgDuNuYWgutn8BEcBhAT4/edit?slide=id.h4187120011efe998_0_0#slide=id.h4187120011efe998_0_0
