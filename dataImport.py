import kagglehub

# Download latest version
path = kagglehub.dataset_download("sandhiwangiyana/spacenet-6-multisensor-allweather-mapping")

print("Path to dataset files:", path)