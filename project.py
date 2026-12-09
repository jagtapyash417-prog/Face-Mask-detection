
import numpy as np

np.set_printoptions(precision=3, suppress=True)


def sigmoid(z):
    
    return 1.0 / (1.0 + np.exp(-z))



I = np.array([[100, 120, 200, 220],
              [110, 130, 210, 230],
              [ 50,  70, 150, 170],
              [ 60,  80, 160, 180]], dtype=float)
print('Image matrix I:')
print(I)
print('Shape of I:', I.shape)


rgb = np.array([200, 100, 50])
gray_weights = np.array([0.299, 0.587, 0.114])
print('\nGray value of pixel (200,100,50):', gray_weights @ rgb)   


R = I.reshape(2, 2, 2, 2).mean(axis=(1, 3))
print('\nResized matrix R:')
print(R)


R_norm = R / 255.0
print('\nNormalized matrix:')
print(R_norm)


x = np.round(R_norm, 2).flatten()
print('\nFeature vector x =', x)


w = np.array([2.0, -1.5, 1.0, -0.5])
b = -0.2
dot = np.dot(w, x)
z = dot + b
print('\nDot product w.x =', dot)          
print('Score z =', z)                      
print('Sigmoid(z) =', sigmoid(z))          
print('Label:', 'Mask' if sigmoid(z) >= 0.5 else 'No Mask')


X = np.array([[0.45, 0.84, 0.25, 0.65],
              [0.20, 0.30, 0.80, 0.90],
              [0.90, 0.10, 0.60, 0.20]])
z_all = X @ w + b                           
p_all = sigmoid(z_all)
labels = np.where(p_all >= 0.5, 'Mask', 'No Mask')
print('\nScores z:', z_all)
print('Probabilities:', p_all)
print('Labels:', labels)



X_toy = np.array([[0.80, 0.70], [0.75, 0.65], [0.85, 0.72],    
                  [0.30, 0.70], [0.25, 0.60], [0.35, 0.68]])   
y_toy = np.array([0, 0, 0, 1, 1, 1], dtype=float)

A = np.hstack([X_toy, np.ones((6, 1))])     
theta, residuals, rank, sv = np.linalg.lstsq(A, y_toy, rcond=None)
w_ls, b_ls = theta[:2], theta[2]
print('\nLeast-squares weights:', w_ls, ' bias:', b_ls)
print('Predicted labels:', (A @ theta >= 0.5).astype(int),
      ' True labels:', y_toy.astype(int))

#2

import sys
import cv2                                                                                   #read and process image     
import joblib                                                                                #save trained ML model
import matplotlib.pyplot as plt
from train_mask_detector import preprocess_image, MODEL_PATH


def predict_image(image_path):
    model = joblib.load(MODEL_PATH)
    x = preprocess_image(image_path)
    if x is None:
        raise ValueError('Could not read image: ' + image_path)
    x = x.reshape(1, -1)                          

    z = model.decision_function(x)[0]             
    p_mask = model.predict_proba(x)[0, 1]         
    label = 'Mask' if p_mask >= 0.5 else 'No Mask'
    return label, z, p_mask


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python predict_mask.py path/to/image.jpg')
        sys.exit(1)
    path = sys.argv[1]
    label, z, p_mask = predict_image(path)
    print('Score z = ' + str(round(float(z), 3)) + ' | P(Mask) = ' + str(round(float(p_mask), 3)))
    print('Predicted label:', label)

    original = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)  
    plt.imshow(original)
    plt.title('Prediction: ' + label + '  (P(Mask) = ' + str(round(float(p_mask), 2)) + ')')
    plt.axis('off')
    plt.show()

    import os
import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression                                                   #ML library
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)

DATASET_DIR = 'dataset'
IMG_SIZE = 64                       
MODEL_PATH = 'mask_model.joblib'
CLASSES = {'without_mask': 0, 'with_mask': 1}     
VALID_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def preprocess_image(path):
    '''Image file -> normalized feature vector of length IMG_SIZE*IMG_SIZE.'''
    img = cv2.imread(path)                              
    if img is None:                                     
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)        
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))    
    normalized = resized.astype('float32') / 255.0      
    return normalized.flatten()                         


def load_dataset(dataset_dir):
    '''Read all images and build the data matrix X (m x n) and label vector y (m,).'''
    X, y = [], []
    for folder, label in CLASSES.items():
        folder_path = os.path.join(dataset_dir, folder)
        if not os.path.isdir(folder_path):
            raise FileNotFoundError('Folder not found: ' + folder_path)
        for filename in sorted(os.listdir(folder_path)):
            if filename.lower().endswith(VALID_EXT):
                vector = preprocess_image(os.path.join(folder_path, filename))
                if vector is not None:
                    X.append(vector)
                    y.append(label)
    if len(X) == 0:
        raise ValueError('No images were loaded. Check the dataset folders.')
    return np.array(X, dtype=np.float32), np.array(y)


def save_plots(model, y_test, y_pred):
    '''Save the confusion matrix and the weight vector (as a 64x64 image).'''
    import matplotlib
    matplotlib.use('Agg')            
    import matplotlib.pyplot as plt

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=['No Mask', 'Mask'])
    plt.title('Confusion Matrix (test set)')
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    
    w_image = model.coef_[0].reshape(IMG_SIZE, IMG_SIZE)
    plt.imshow(w_image, cmap='coolwarm')
    plt.colorbar(label='weight value')
    plt.title('Learned weight vector w shown as a 64 x 64 image')
    plt.savefig('weight_map.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
   
    X, y = load_dataset(DATASET_DIR)
    print('Data matrix X shape:', X.shape)
    print('Mask images:', int(y.sum()), '| No-mask images:', int((y == 0).sum()))

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print('Training images:', X_train.shape[0], '| Testing images:', X_test.shape[0])

    
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)
    w = model.coef_[0]                   
    b = model.intercept_[0]
    print('Weight vector shape:', w.shape, '| bias b =', round(float(b), 4))

   
    z_manual = X_test @ w + b            
    same = np.allclose(z_manual, model.decision_function(X_test), atol=1e-4)
    print('Manual z = Xw + b matches scikit-learn:', same)

    
    y_pred = model.predict(X_test)
    print('\nAccuracy :', round(accuracy_score(y_test, y_pred), 4))
    print('Precision:', round(precision_score(y_test, y_pred, zero_division=0), 4))
    print('Recall   :', round(recall_score(y_test, y_pred, zero_division=0), 4))
    print('F1-score :', round(f1_score(y_test, y_pred, zero_division=0), 4))
    print('\nConfusion matrix [rows = true, columns = predicted]:')
    print(confusion_matrix(y_test, y_pred))
    print('\n', classification_report(y_test, y_pred,
                                       target_names=['No Mask', 'Mask'], zero_division=0))

    
    joblib.dump(model, MODEL_PATH)
    save_plots(model, y_test, y_pred)
    print('Saved:', MODEL_PATH, ', confusion_matrix.png, weight_map.png')


if __name__ == '__main__':
    main()

