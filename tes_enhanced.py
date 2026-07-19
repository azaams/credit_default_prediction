import logging
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CreditDefaultPipeline:
    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path = test_path
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        logger.info("Loading datasets...")
        self.df_train = pd.read_csv(self.train_path)
        self.df_test = pd.read_csv(self.test_path)
        
        column_mapping = {
            'PAY_0': 'PAY_SEPT', 'PAY_2': 'PAY_AUG', 'PAY_3': 'PAY_JUL',
            'PAY_4': 'PAY_JUN', 'PAY_5': 'PAY_MAY', 'PAY_6': 'PAY_APR',
            'BILL_AMT1': 'BILL_AMT_SEPT', 'BILL_AMT2': 'BILL_AMT_AUG', 'BILL_AMT3': 'BILL_AMT_JUL',
            'BILL_AMT4': 'BILL_AMT_JUN', 'BILL_AMT5': 'BILL_AMT_MAY', 'BILL_AMT6': 'BILL_AMT_APR',
            'PAY_AMT1': 'PAY_AMT_SEPT', 'PAY_AMT2': 'PAY_AMT_AUG', 'PAY_AMT3': 'PAY_AMT_JUL',
            'PAY_AMT4': 'PAY_AMT_JUN', 'PAY_AMT5': 'PAY_AMT_MAY', 'PAY_AMT6': 'PAY_AMT_APR',
            'default payment next month': 'DEFAULT'
        }
        
        self.df_train.rename(columns=column_mapping, inplace=True)
        self.df_test.rename(columns=column_mapping, inplace=True)
        
    def clean_data(self):
        logger.info("Cleaning anomalous values...")
        for df in [self.df_train, self.df_test]:
            df['EDUCATION'] = df['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
            df['MARRIAGE'] = df['MARRIAGE'].replace({0: 3})
            
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        df_new = df.copy()
        pay_cols = ['PAY_SEPT', 'PAY_AUG', 'PAY_JUL', 'PAY_JUN', 'PAY_MAY', 'PAY_APR']
        bill_cols = ['BILL_AMT_SEPT', 'BILL_AMT_AUG', 'BILL_AMT_JUL', 'BILL_AMT_JUN', 'BILL_AMT_MAY', 'BILL_AMT_APR']
        pay_amt_cols = ['PAY_AMT_SEPT', 'PAY_AMT_AUG', 'PAY_AMT_JUL', 'PAY_AMT_JUN', 'PAY_AMT_MAY', 'PAY_AMT_APR']
        
        df_new['DELAYED_MONTHS'] = (df_new[pay_cols] > 0).sum(axis=1)
        
        for bill in bill_cols:
            month = bill.split('_')[-1]
            df_new[f'UTIL_{month}'] = (df_new[bill] / df_new['LIMIT_BAL']).clip(upper=1.5)
            
        df_new['MEAN_BILL_AMT'] = df_new[bill_cols].mean(axis=1)
        df_new['MEAN_PAY_AMT'] = df_new[pay_amt_cols].mean(axis=1)
        
        return df_new

    def prepare_data(self):
        logger.info("Applying feature engineering...")
        self.train_fe = self.feature_engineering(self.df_train)
        self.test_fe = self.feature_engineering(self.df_test)
        
        X = self.train_fe.drop('DEFAULT', axis=1)
        y = self.train_fe['DEFAULT']
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        logger.info("Handling class imbalance via SMOTE...")
        smote = SMOTE(random_state=42)
        self.X_train_sm, self.y_train_sm = smote.fit_resample(self.X_train, self.y_train)
        
        logger.info("Scaling features...")
        self.X_train_scaled = pd.DataFrame(self.scaler.fit_transform(self.X_train_sm), columns=X.columns)
        self.X_val_scaled = pd.DataFrame(self.scaler.transform(self.X_val), columns=X.columns)
        
        if 'DEFAULT' in self.test_fe.columns:
            self.X_test = self.test_fe.drop('DEFAULT', axis=1)
        else:
            self.X_test = self.test_fe.copy()
            
        self.X_test_scaled = pd.DataFrame(self.scaler.transform(self.X_test), columns=X.columns)

    def train_models(self):
        logger.info("Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
        rf.fit(self.X_train_sm, self.y_train_sm)
        self.models['Random Forest'] = rf
        
        logger.info("Training XGBoost...")
        ratio = float(np.sum(self.y_train == 0)) / np.sum(self.y_train == 1)
        xgb_model = xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, 
            scale_pos_weight=ratio * 0.8, random_state=42, n_jobs=-1
        )
        X_train_orig_scaled = pd.DataFrame(self.scaler.transform(self.X_train), columns=self.X_train.columns)
        xgb_model.fit(X_train_orig_scaled, self.y_train)
        self.models['XGBoost'] = xgb_model

    def evaluate(self):
        logger.info("Evaluating models...")
        for name, model in self.models.items():
            y_pred = model.predict(self.X_val_scaled)
            y_pred_proba = model.predict_proba(self.X_val_scaled)[:, 1]
            
            f1 = f1_score(self.y_val, y_pred)
            auc = roc_auc_score(self.y_val, y_pred_proba)
            
            logger.info(f"{name} Performance -> F1-Score: {f1:.4f}, ROC-AUC: {auc:.4f}")
            self.results[name] = {'predictions': y_pred, 'probabilities': y_pred_proba}
            
    def generate_predictions(self):
        logger.info("Generating predictions for the test set...")
        best_model = self.models['XGBoost']
        y_test_pred = best_model.predict(self.X_test_scaled)
        
        submission = pd.DataFrame({'ID': self.df_test['ID'] if 'ID' in self.df_test.columns else self.df_test.index, 'DEFAULT': y_test_pred})
        submission.to_csv('submission.csv', index=False)
        logger.info("Saved predictions to submission.csv")

    def run(self):
        self.load_data()
        self.clean_data()
        self.prepare_data()
        self.train_models()
        self.evaluate()
        self.generate_predictions()
        logger.info("Pipeline executed successfully.")

if __name__ == "__main__":
    pipeline = CreditDefaultPipeline('dataset/train.csv', 'dataset/test.csv')
    pipeline.run()
