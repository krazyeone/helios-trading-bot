"""
LSTM Neural Network pentru Trading Bot
Complement pentru XGBoost — vede secvențe în timp

Utilizare:
    from lstm_model import LSTMSignal
    lstm = LSTMSignal()
    lstm.train(df)
    signal, conf = lstm.predict(df)
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import logging
import os

log = logging.getLogger(__name__)

SEQUENCE_LEN = 15  # ultimele 15 candle-uri
FEATURES = [
    "rsi", "macd", "macd_signal",
    "bb_pos", "atr_pct", "close_pct",
    "adx", "ema_dist_20"
]

class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super(LSTMNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.1),  # Reduced from 0.2 for inference speed
            nn.Linear(32, 2)  # 2 classes: DOWN, UP
        )

    def forward(self, x):
        device = x.device
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])  # last timestep
        return out


class LSTMSignal:
    def __init__(self):
        self.models  = {}  # per symbol
        self.scalers = {}  # per symbol
        self.trained = False

    def _prepare_sequences(self, df: pd.DataFrame, symbol: str):
        """Pregătește secvențe pentru LSTM."""
        from sklearn.preprocessing import StandardScaler

        # Verifică features disponibile
        available = [f for f in FEATURES if f in df.columns]
        if len(available) < 5:
            return None, None, None, None

        data = df[available].copy().dropna()
        if len(data) < SEQUENCE_LEN + 10:
            return None, None, None, None

        # Normalizare
        scaler = StandardScaler()
        scaled = scaler.fit_transform(data.values)
        self.scalers[symbol] = (scaler, available)

        # Creare secvențe
        X, y = [], []
        FORWARD  = 3
        MIN_MOVE = 0.0003

        closes = df["close"].values
        for i in range(SEQUENCE_LEN, len(scaled) - FORWARD):
            X.append(scaled[i-SEQUENCE_LEN:i])
            future_return = (closes[i+FORWARD] - closes[i]) / closes[i]
            label = 1 if future_return > MIN_MOVE else 0
            y.append(label)

        if len(X) < 20:
            return None, None, None, None

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.long)
        return X, y, scaler, available

    def train(self, df: pd.DataFrame, symbol: str, epochs=20):
        """Antrenează LSTM pentru un simbol."""
        try:
            log.info(f"LSTM training {symbol}...")
            X, y, scaler, available = self._prepare_sequences(df, symbol)

            if X is None:
                log.warning(f"LSTM: insufficient data for {symbol}")
                return 0.0

            # Split
            split  = int(len(X) * 0.8)
            X_train, X_test = torch.FloatTensor(X[:split]), torch.FloatTensor(X[split:])
            y_train, y_test = torch.LongTensor(y[:split]),  torch.LongTensor(y[split:])

            # Model
            model     = LSTMNet(input_size=len(available))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()

            # Training
            model.train()
            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = model(X_train)
                loss    = criterion(outputs, y_train)
                loss.backward()
                optimizer.step()

            # Evaluare
            model.eval()
            with torch.no_grad():
                test_out = model(X_test)
                preds    = torch.argmax(test_out, dim=1)
                acc      = (preds == y_test).float().mean().item()

            self.models[symbol] = model
            log.info(f"LSTM {symbol} accuracy: {acc:.2%}")
            return acc

        except Exception as e:
            log.error(f"LSTM training error for {symbol}: {e}")
            return 0.0

    def train_all(self, df: pd.DataFrame):
        """Antrenează LSTM pentru toate simbolurile."""
        accuracies = []
        for symbol in df["symbol"].unique():
            sym_df = df[df["symbol"] == symbol].copy()
            acc    = self.train(sym_df, symbol)
            if acc > 0:
                accuracies.append(acc)

        avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
        self.trained = len(self.models) > 0
        log.info(f"LSTM avg accuracy: {avg_acc:.2%}")
        return avg_acc

    def predict(self, df: pd.DataFrame, symbol: str) -> tuple[str, float]:
        """
        Prezice semnalul pentru ultimele SEQUENCE_LEN candle-uri.
        Returns: (signal, confidence)
          signal: 'buy', 'sell', 'hold'
          confidence: 0.0 - 1.0
        """
        if not self.trained or symbol not in self.models:
            return "hold", 0.0

        try:
            scaler, available = self.scalers[symbol]
            data   = df[available].copy().dropna()

            if len(data) < SEQUENCE_LEN:
                return "hold", 0.0

            # Ultimele SEQUENCE_LEN candle-uri
            recent = data.iloc[-SEQUENCE_LEN:].values
            scaled = scaler.transform(recent)
            X      = torch.FloatTensor(scaled).unsqueeze(0)  # batch of 1

            model = self.models[symbol]
            model.eval()  # Disables all dropout & batch norm
            with torch.no_grad():
                output = model(X)
                probs  = torch.softmax(output, dim=1)[0]
                pred   = torch.argmax(probs).item()
                conf   = probs[pred].item()

            signal = "buy" if pred == 1 else "sell"
            return signal, conf

        except Exception as e:
            log.error(f"LSTM predict error for {symbol}: {e}")
            return "hold", 0.0

    def save(self, path="lstm_models"):
        """Salvează modelele."""
        os.makedirs(path, exist_ok=True)
        for symbol, model in self.models.items():
            torch.save(model.state_dict(), f"{path}/lstm_{symbol}.pt")
        log.info(f"LSTM models saved to {path}/")

    def load(self, df: pd.DataFrame, path="lstm_models"):
        """Încarcă modelele salvate."""
        if not os.path.exists(path):
            return False
        loaded = 0
        for symbol in df["symbol"].unique() if df is not None else []:
            model_path = f"{path}/lstm_{symbol}.pt"
            if os.path.exists(model_path):
                X, y, scaler, available = self._prepare_sequences(
                    df[df["symbol"]==symbol].copy(), symbol
                )
                if X is not None:
                    model = LSTMNet(input_size=len(available))
                    model.load_state_dict(torch.load(model_path))
                    model.eval()
                    self.models[symbol] = model
                    loaded += 1
        self.trained = loaded > 0
        log.info(f"LSTM loaded {loaded} models")
        return self.trained


# Test rapid
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing LSTM module...")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Test cu date sintetice
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "close":       np.cumsum(np.random.randn(n) * 0.001) + 1.15,
        "rsi":         np.random.uniform(30, 70, n),
        "macd":        np.random.randn(n) * 0.0001,
        "macd_signal": np.random.randn(n) * 0.0001,
        "macd_diff":   np.random.randn(n) * 0.0001,
        "bb_pos":      np.random.uniform(0, 1, n),
        "atr_pct":     np.random.uniform(0.001, 0.005, n),
        "close_pct":   np.random.randn(n) * 0.001,
        "ema_dist_20": np.random.randn(n) * 0.001,
        "ema_dist_50": np.random.randn(n) * 0.001,
        "adx":         np.random.uniform(15, 45, n),
        "symbol":      "EURUSD"
    })

    lstm = LSTMSignal()
    acc  = lstm.train_all(df)
    print(f"Test accuracy: {acc:.2%}")

    signal, conf = lstm.predict(df, "EURUSD")
    print(f"Test signal: {signal} (conf: {conf:.1%})")
    print("LSTM module OK!")
