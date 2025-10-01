import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, roc_curve)
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
import logging
import os

logger = logging.getLogger(__name__)

# Ensure the 'models' and 'results' directories exist
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

class NeuralNetworkClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout_rate=0.3):
        super(NeuralNetworkClassifier, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class SupervisedModels:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.results = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_data(self):
        """Load enriched dataset"""
        logger.info("Loading enriched dataset")
        # Simulate a dataset if the file doesn't exist
        file_path = 'data/employee_enriched.csv'
        if not os.path.exists(file_path):
            self._create_dummy_data(file_path)
            
        self.df = pd.read_csv(file_path)
        
        # Prepare features (exclude non-predictive columns)
        exclude_cols = ['employee_id', 'gender', 'department', 'promotion', 'bonus', 'demotion', 'employee_type']
        self.feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        
        # Handle missing values
        self.X = self.df[self.feature_cols].fillna(0)
        
        # Target variables
        self.targets = {
            'promotion': self.df['promotion'],
            'bonus': self.df['bonus'],
            'demotion': self.df['demotion']
        }
        
        # Save feature columns for consistent prediction
        import json
        with open('models/feature_columns.json', 'w') as f:
            json.dump(self.feature_cols, f)
        
        logger.info(f"Dataset shape: {self.X.shape}")
        logger.info(f"Features: {len(self.feature_cols)}")
        logger.info(f"Feature columns saved to models/feature_columns.json")
    
    def _create_dummy_data(self, file_path):
        """Creates a dummy CSV for testing if none exists."""
        logger.warning(f"Dummy dataset not found at {file_path}. Creating a dummy file.")
        # Ensure the data directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        data = {
            'employee_id': range(1000),
            'age': np.random.randint(22, 60, 1000),
            'gender': np.random.choice(['Male', 'Female'], 1000),
            'department': np.random.choice(['IT', 'HR', 'Sales'], 1000),
            'salary': np.random.randint(50000, 150000, 1000),
            'performance_score': np.random.uniform(0.1, 1.0, 1000),
            'years_at_company': np.random.randint(1, 15, 1000),
            'punctuality_score': np.random.uniform(0.5, 1.0, 1000),
            'project_completion_rate': np.random.uniform(0.6, 1.0, 1000),
            'overtime_hours': np.random.randint(0, 40, 1000),
            'report_submission_timeliness': np.random.uniform(0.7, 1.0, 1000),
            'promotion': np.random.choice([0, 1], 1000, p=[0.9, 0.1]),
            'bonus': np.random.choice([0, 1], 1000, p=[0.8, 0.2]),
            'demotion': np.random.choice([0, 1], 1000, p=[0.95, 0.05])
        }
        
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
        logger.info("Dummy dataset created successfully.")

    def train_models(self):
        """Train XGBoost and Neural Network models for each target"""
        logger.info("Training supervised models")
        
        self.load_data()
        
        for target_name, y in self.targets.items():
            logger.info(f"Training models for {target_name}")
            
            # Check class distribution
            class_counts = y.value_counts()
            logger.info(f"{target_name} class distribution: {class_counts.to_dict()}")
            
            # Split data with stratification if possible
            try:
                if len(class_counts) > 1 and class_counts.min() >= 2:
                    # Stratify if we have at least 2 samples of each class
                    X_train, X_test, y_train, y_test = train_test_split(
                        self.X, y, test_size=0.2, random_state=42, stratify=y
                    )
                else:
                    # No stratification if classes are too imbalanced
                    logger.warning(f"Skipping stratification for {target_name} due to class imbalance")
                    X_train, X_test, y_train, y_test = train_test_split(
                        self.X, y, test_size=0.2, random_state=42
                    )
            except ValueError as e:
                logger.warning(f"Stratification failed for {target_name}: {str(e)}")
                X_train, X_test, y_train, y_test = train_test_split(
                    self.X, y, test_size=0.2, random_state=42
                )
            
            # Scale features for neural network
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers[target_name] = scaler
            
            # Save scaler for consistent prediction
            joblib.dump(scaler, f'models/scaler_{target_name}.pkl')
            
            # Train XGBoost
            xgb_model = self._train_xgboost(X_train, X_test, y_train, y_test, target_name)
            
            # Train Neural Network
            nn_model = self._train_neural_network(
                X_train_scaled, X_test_scaled, y_train, y_test, target_name
            )
            
            # Store models
            self.models[target_name] = {
                'xgboost': xgb_model,
                'neural_network': nn_model,
                'test_data': (X_test, X_test_scaled, y_test)
            }
            
        logger.info("Model training completed")
        
    def _train_xgboost(self, X_train, X_test, y_train, y_test, target_name):
        """Train XGBoost classifier with hyperparameter tuning"""
        logger.info(f"Training XGBoost for {target_name}")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6],
            'learning_rate': [0.01, 0.1],
        }
        
        # Initialize XGBoost
        xgb_model = xgb.XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            xgb_model, param_grid, cv=3, scoring='roc_auc', 
            n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        # Best model
        best_xgb = grid_search.best_estimator_
        
        # Save model
        joblib.dump(best_xgb, f'models/xgboost_{target_name}.pkl')
        
        logger.info(f"XGBoost best params for {target_name}: {grid_search.best_params_}")
        
        return best_xgb
        
    def _train_neural_network(self, X_train, X_test, y_train, y_test, target_name):
        """Train Neural Network classifier"""
        logger.info(f"Training Neural Network for {target_name}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1).to(self.device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        
        # Initialize model
        model = NeuralNetworkClassifier(X_train.shape[1]).to(self.device)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        # Training loop
        model.train()
        for epoch in range(50): # Reduced epochs for faster testing
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 10 == 0:
                logger.info(f'NN Epoch {epoch}, Loss: {epoch_loss/len(train_loader):.4f}')
        
        # Save model
        torch.save(model.state_dict(), f'models/neural_network_{target_name}.pth')
        
        return model
        
    def evaluate_models(self):
        """Evaluate all trained models"""
        logger.info("Evaluating models")
        
        for target_name in self.targets.keys():
            logger.info(f"Evaluating models for {target_name}")
            
            X_test, X_test_scaled, y_test = self.models[target_name]['test_data']
            xgb_model = self.models[target_name]['xgboost']
            nn_model = self.models[target_name]['neural_network']
            
            # XGBoost predictions
            xgb_pred = xgb_model.predict(X_test)
            xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
            
            # Neural Network predictions
            nn_model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)
                nn_pred_proba = nn_model(X_test_tensor).cpu().numpy().flatten()
                nn_pred = (nn_pred_proba > 0.5).astype(int)
            
            # Calculate metrics
            models_results = {}
            
            for model_name, pred, pred_proba in [
                ('XGBoost', xgb_pred, xgb_pred_proba),
                ('Neural Network', nn_pred, nn_pred_proba)
            ]:
                # Check if we have both classes in y_test for AUC calculation
                unique_classes = len(np.unique(y_test))
                
                if unique_classes > 1:
                    try:
                        auc_score = roc_auc_score(y_test, pred_proba)
                    except ValueError:
                        auc_score = 0.5  # Default for undefined AUC
                else:
                    auc_score = 0.5  # Default when only one class present
                    logger.warning(f"Only one class present in {target_name} test set. AUC set to 0.5")
                
                metrics = {
                    'accuracy': accuracy_score(y_test, pred),
                    'precision': precision_score(y_test, pred, zero_division=0),
                    'recall': recall_score(y_test, pred, zero_division=0),
                    'f1': f1_score(y_test, pred, zero_division=0),
                    'auc_roc': auc_score
                }
                models_results[model_name] = metrics
                
                logger.info(f"{model_name} - {target_name}: "
                          f"Accuracy: {metrics['accuracy']:.3f}, "
                          f"F1: {metrics['f1']:.3f}, "
                          f"AUC-ROC: {metrics['auc_roc']:.3f}")
            
            self.results[target_name] = models_results
            
            # Create visualizations
            self._create_evaluation_plots(target_name, y_test, xgb_pred, xgb_pred_proba, 
                                        nn_pred, nn_pred_proba)
        
        # Save results summary
        self._save_results_summary()
        
    def _create_evaluation_plots(self, target_name, y_test, xgb_pred, xgb_pred_proba, 
                               nn_pred, nn_pred_proba):
        """Create evaluation plots for models"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Confusion matrices
        cm_xgb = confusion_matrix(y_test, xgb_pred)
        sns.heatmap(cm_xgb, annot=True, fmt='d', ax=axes[0, 0], cmap='Blues')
        axes[0, 0].set_title(f'XGBoost - Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        cm_nn = confusion_matrix(y_test, nn_pred)
        sns.heatmap(cm_nn, annot=True, fmt='d', ax=axes[1, 0], cmap='Blues')
        axes[1, 0].set_title(f'Neural Network - Confusion Matrix')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # ROC curves (only if we have both classes)
        if len(np.unique(y_test)) > 1:
            try:
                fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_pred_proba)
                fpr_nn, tpr_nn, _ = roc_curve(y_test, nn_pred_proba)
                
                xgb_auc = roc_auc_score(y_test, xgb_pred_proba)
                nn_auc = roc_auc_score(y_test, nn_pred_proba)
                
                axes[0, 1].plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {xgb_auc:.3f})')
                axes[0, 1].plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {nn_auc:.3f})')
                axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random')
                axes[0, 1].set_xlabel('False Positive Rate')
                axes[0, 1].set_ylabel('True Positive Rate')
                axes[0, 1].set_title('ROC Curves')
                axes[0, 1].legend()
                axes[0, 1].grid(True)
            except ValueError:
                axes[0, 1].text(0.5, 0.5, 'ROC curve not available\n(single class in test set)', 
                               ha='center', va='center', transform=axes[0, 1].transAxes)
                axes[0, 1].set_title('ROC Curves - Not Available')
        else:
            axes[0, 1].text(0.5, 0.5, 'ROC curve not available\n(single class in test set)', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('ROC Curves - Not Available')
        
        # Feature importance (XGBoost only)
        if hasattr(self.models[target_name]['xgboost'], 'feature_importances_'):
            importance = self.models[target_name]['xgboost'].feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_cols,
                'importance': importance
            }).sort_values('importance', ascending=False).head(15)
            
            sns.barplot(x='importance', y='feature', data=feature_importance, ax=axes[0, 2])
            axes[0, 2].set_title('XGBoost Feature Importance')
            axes[0, 2].set_xlabel('Feature Importance')
            axes[0, 2].set_ylabel('')
        
        # Prediction distribution
        sns.histplot(xgb_pred_proba, bins=30, alpha=0.7, label='XGBoost', ax=axes[1, 1], stat='density')
        sns.histplot(nn_pred_proba, bins=30, alpha=0.7, label='Neural Network', ax=axes[1, 1], stat='density')
        axes[1, 1].set_xlabel('Prediction Probability')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Prediction Probability Distribution')
        axes[1, 1].legend()
        
        # Model comparison
        metrics_df = pd.DataFrame(self.results[target_name]).T
        metrics_df.plot(kind='bar', ax=axes[1, 2])
        axes[1, 2].set_title('Model Comparison')
        axes[1, 2].set_xlabel('Model')
        axes[1, 2].set_ylabel('Score')
        axes[1, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.suptitle(f'Model Evaluation - {target_name.capitalize()}', fontsize=16)
        plt.tight_layout()
        plt.savefig(f'results/model_evaluation_{target_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _save_results_summary(self):
        """Save comprehensive results summary"""
        logger.info("Saving results summary")
        
        # Create summary dataframe
        summary_data = []
        for target_name, models_results in self.results.items():
            for model_name, metrics in models_results.items():
                row = {'target': target_name, 'model': model_name}
                row.update(metrics)
                summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('results/model_results_summary.csv', index=False)
        
        # Create comparison visualization
        plt.figure(figsize=(15, 10))
        
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']
        n_metrics = len(metrics)
        
        for i, metric in enumerate(metrics):
            plt.subplot(2, 3, i+1)
            
            pivot_data = summary_df.pivot(index='target', columns='model', values=metric)
            pivot_data.plot(kind='bar', ax=plt.gca())
            plt.title(f'{metric.upper().replace("_", "-")} Comparison')
            plt.xlabel('Target Variable')
            plt.ylabel(metric.capitalize())
            plt.legend(title='Model')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('results/models_comparison_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Model evaluation completed and results saved")

def run_supervised_training():
    """Run supervised model training pipeline"""
    models = SupervisedModels()
    models.train_models()
    models.evaluate_models()
    return models

if __name__ == "__main__":
    run_supervised_training()