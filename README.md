# Heart Disease Prediction

This project is a machine learning application that predicts the likelihood of a patient having heart disease based on various medical attributes. It includes a Jupyter Notebook for model development and a Flask web application for user interaction.

## Project Structure

```
├───dataset.csv
├───Heart Disease Prediction.ipynb
├───requirements.txt
├───web_app/
│   ├───app.py
│   ├───model.pkl
│   ├───model.py
│   ├───static/
│   │   └───style.css
│   └───templates/
│       ├───index.html
│       └───result.html
```

## Setup and Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Heart-Disease-Prediction
```

### 2. Create a Virtual Environment

It is recommended to use a virtual environment to manage project dependencies.

```bash
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows
.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

Install the required Python libraries using pip and the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

## Usage

### Running the Web Application

To start the Flask web application, run the following command:

```bash
python web_app/app.py
```

The application will be accessible at `http://127.0.0.1:5000` in your web browser.

### Jupyter Notebook

The `Heart Disease Prediction.ipynb` notebook contains the code for data exploration, model training, and evaluation. You can use Jupyter Notebook or JupyterLab to view and run the notebook.
