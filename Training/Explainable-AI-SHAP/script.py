import numpy as np
import shap
fixed_images = 0
target = 0
Tokenizer = 0
note = ''
def predict_output(texts, images_batches):
    return 0

def explain_text(texts):
    images_batch = np.repeat(fixed_images, repeats = len(texts), axis = 0)

    probs = predict_output(texts, images_batch)
    return probs[:, target]

text_masker = shap.maskers.Text(Tokenizer)
text_explainer = shap.Explainer(explain_text, text_masker)
text_shap_values = text_explainer(note, max_evals = 100)
shap.plots.text(text_shap_values[0])

def explain_one_image(image_id, max_evals = 100):
    original_image = fixed_images[0, image_id]
    def predict_image(masked_images):
        images_batch = np.repeat(
            fixed_images, repeats = len(masked_images),
            axis = 0 
        ).copy()
        images_batch[:, image_id] = masked_images
        texts_batch = [note]*len(masked_images)
        probs = predict_output(texts_batch, images_batch)
        return probs[:, target]
    image_masker = shap.maskers.Image("blur(16,16)"
    original_image.shape)

    image_explainer = shap.Explainer(
        predict_image,
        image_masker
    )
    image_shap_values = image_explainer(original_image[np.newaxis,...], max_evals = max_evals)
    return image_shap_values


