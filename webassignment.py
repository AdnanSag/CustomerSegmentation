import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

def load_data(filepath):
    """
    Bu fonksiyon veri setini verilen dosya yolundan okur ve verinin yapısını anlamak için 
    genel istatistikleri, sütun isimlerini, eksik veri sayılarını ekrana yazdırır.
    """
    try:
        df = pd.read_csv(filepath)
        print("\n--- Veri Seti Boyutu ---")
        print(f"Satır Sayısı: {len(df)}")
        print(f"Sütun Sayısı: {len(df.columns)}")
        print("\n--- Sütun İsimleri ---")
        print(df.columns.tolist())
        print("\n--- Veri Tipleri ---")
        print(df.dtypes)
        print("\n--- İlk 5 Satır (Head) ---")
        print(df.head())
        print("\n--- Eksik Veri Sayıları ---")
        print(df.isnull().sum())
        print("\n--- Veri Seti İstatistikleri ---")
        print(df.describe())
        print("\n--- spending score dağılımı ---")
        print(df['Spending_Score'].value_counts())
        print("\n--- Veri Seti Kategorik Değerleri ---")
        # Kategorik (string) sütunların alabileceği eşsiz değerleri yazdırır
        for column in df.columns:
            if(df[column].dtype == "string"):
                print(column, df[column].unique())
        return df
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        return None

def preprocessing(df):
    """
    Model eğitiminden önce veriyi derin öğrenmeye uygun hale getirmek (temizleme, ölçeklendirme)
    için gerekli ön işleme adımlarını içerir.
    """
    # 1. Gereksiz Sütunları Atma: ID sütunu kişinin kimliğini belirtir, bir öğrenme değeri taşımaz.
    if "ID" in df.columns:
        df = df.drop("ID", axis=1)

    # 2. Eksik Veri Doldurma (Imputation): Boş kalan satırları sayısal veriler için ortalamayla,
    # kategorik veriler için en çok geçen (mode) değer ile dolduruyoruz.
    for column in df.columns:
        if df[column].dtype == "object" or df[column].dtype == "string":
            df[column] = df[column].fillna(df[column].mode()[0])
        else:
            df[column] = df[column].fillna(df[column].mean())

    # 3. Özellikleri (X) ve Hedefi (y) Ayırma:
    X = df.drop("Segmentation", axis=1)
    y_raw = df["Segmentation"]
    
    # Hedef Değişkeni Sayısallaştırma: 'A', 'B', 'C', 'D' değerlerini sayısal çevirir.
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # 4. Veriyi Train (Eğitim) ve Test olarak bölme (%80 eğitim, %20 test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

    # İşlenecek sütunları kategorik ve sayısal (sürekli) olarak gruplandırıyoruz.
    cat_cols = ["Gender", "Ever_Married", "Graduated", "Profession", "Var_1", "Spending_Score"]
    num_cols = ["Age", "Work_Experience", "Family_Size"]

    # OneHotEncoder: Kategorik verileri (örn: Cinsiyet) 0 ve 1'lerden oluşan sütunlara çevirir.
    encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
    # StandardScaler: Sayısal verileri ortalaması 0, standart sapması 1 olacak şekilde dengeler.
    scaler = StandardScaler()

    # Eğitim verisi üzerinde öğrenme (fit) ve dönüşüm (transform) işlemi yapıyoruz.
    X_train_encoded = encoder.fit_transform(X_train[cat_cols])
    X_train_scaled = scaler.fit_transform(X_train[num_cols])
    
    # Test verisinde SADECE transform yapıyoruz (Leakage'i yani veri sızmasını engellemek için)
    X_test_encoded = encoder.transform(X_test[cat_cols])
    X_test_scaled = scaler.transform(X_test[num_cols])

    # Dönüştürülen kategorik ve sayısal sütunları yan yana birleştiriyoruz.
    X_train_final = np.hstack((X_train_encoded, X_train_scaled))
    X_test_final = np.hstack((X_test_encoded, X_test_scaled))

    # 5. Tensor Dönüşümü: PyTorch modelinin işleyebilmesi için numpy dizilerini Float Tensor'a çeviriyoruz.
    X_train_tensor = torch.tensor(X_train_final, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_final, dtype=torch.float32)
    
    # Çoklu sınıflandırma için hedef değişkenler Long tipinde tam sayı olmalıdır.
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor, le, encoder, scaler

class CustomerModel(nn.Module):
    """
    Müşteri harcama puanını (Spending Score) tahmin edecek Derin Sinir Ağı (Deep Neural Network) modeli.
    """
    def __init__(self, input_features, num_classes):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Linear(input_features, 128), # Giriş katmanı: Özellik sayısından 128 nörona
            nn.ReLU(),                      # Aktivasyon fonksiyonu: Negatif değerleri 0 yapar
            nn.Dropout(p=0.3),              # Aşırı öğrenmeyi (Overfitting) engellemek için nöronların %30'unu rastgele kapatır
            nn.Linear(128, 64),             # İkinci katman: 128 nörundan 64 nörona
            nn.ReLU(),
            nn.Dropout(p=0.2),              # %20 dropout
            nn.Linear(64, 32),              # Üçüncü katman: 64'ten 32 nörona
            nn.ReLU(),
            nn.Linear(32, num_classes)      # Çıkış katmanı: 32 nörondan 4 (A, B, C, D) sınıfa
        )
        
    def forward(self, x):
        # Verinin katmanlardan geçiş (İleri yayılım) mekanizması
        return self.layer_stack(x)

def main():
    df = load_data("webdataassignment.csv")
    if df is not None:
        X_train, X_test, y_train, y_test, le, encoder, scaler = preprocessing(df)
        
        # DataLoader Oluşturma: Veriyi 64'lük paketler (batch) halinde modele sokarız.
        # Bu işlem hem belleği korur hem de modelin genelleme yeteneğini (generalization) artırır.
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        batch_size = 64
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # Eğitim verisi karıştırılır
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False) # Test verisi karıştırılmaz
        
        # Modelin oluşturulması (Segmentation için 4 sınıf var: A, B, C, D)
        model = CustomerModel(input_features=X_train.shape[1], num_classes=4)
        
        # Sınıf Dengesizliğini Giderme (Class Weights):
        # 'Low' çok fazla, 'High' çok az olduğu için azınlık sınıfların hatalarını daha çok cezalandırırız.
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train.numpy()), y=y_train.numpy())
        weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
        
        # Çok sınıflı problem olduğu için CrossEntropyLoss kayıp fonksiyonunu seçtik.
        loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)
        
        # Adam Optimizasyon algoritması: Ağırlıkları güncelleyecek mekanizma (LR = Başlangıç adım büyüklüğü)
        optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
        
        # Learning Rate Zamanlayıcısı (Scheduler): Test hatası düşmeyi bırakırsa öğrenme oranını otomatik düşürüp hassas ayar yapar.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        def calculate_accuracy(y_true, y_pred):
            # Doğru tahminlerin oranını yüzdelik olarak hesaplar
            correct = torch.eq(y_true, y_pred).sum().item()
            accuracy = (correct / len(y_pred)) * 100
            return accuracy

        epochs = 100
        print(f"\nEğitim Başlıyor... (Batch Size: {batch_size}, Initial LR: 0.001)")
        
        # Eğitim Döngüsü (Epochs)
        for epoch in range(epochs):
            model.train() # Modeli eğitim (train) moduna alır, Dropout vb. özellikler aktifleşir
            train_loss_total = 0
            train_acc_total = 0
            
            # Mini-Batch'ler halinde veriyi modele gönderiyoruz
            for batch_X, batch_y in train_loader:
                # 1. Forward Pass (Tahmin Etme)
                logits = model(batch_X)
                
                # 2. Loss Hesaplama (Tahminimiz gerçek sonuçtan ne kadar uzak?)
                loss = loss_fn(logits, batch_y)
                train_loss_total += loss.item()
                
                # Argmax: En yüksek ihtimalin verildiği sınıfı tahmin olarak seç (Örn: [0.1, 0.8, 0.1] -> 1)
                pred = torch.argmax(logits, dim=1)
                train_acc_total += calculate_accuracy(batch_y, pred)
                
                # 3. Backward Pass & Optimize (Hataları geri yayıp ağırlıkları güncelleme)
                optimizer.zero_grad() # Eskiden kalan gradyanları (türevleri) sıfırlar
                loss.backward()       # Her bir ağırlığın hataya olan katkısını hesaplar
                optimizer.step()      # Ağırlıkları günceller
                
            # O Epoch'a ait ortalama eğitim kaybı ve doğruluğu
            avg_train_loss = train_loss_total / len(train_loader)
            avg_train_acc = train_acc_total / len(train_loader)
            
            # ----------------------------------------
            # Test / Değerlendirme Aşaması
            # ----------------------------------------
            model.eval() # Modeli test moduna alır (Dropout vb. kapanır, ağırlıklar kilitlenir)
            test_loss_total = 0
            test_acc_total = 0
            
            with torch.inference_mode(): # Test sırasında gradyan(türev) hesaplamasını kapatarak bellek tasarrufu sağlar
                for batch_X_test, batch_y_test in test_loader:
                    test_logits = model(batch_X_test)
                    test_loss = loss_fn(test_logits, batch_y_test)
                    test_loss_total += test_loss.item()
                    
                    test_pred = torch.argmax(test_logits, dim=1)
                    test_acc_total += calculate_accuracy(batch_y_test, test_pred)
            
            # O Epoch'a ait ortalama test kaybı ve doğruluğu
            avg_test_loss = test_loss_total / len(test_loader)
            avg_test_acc = test_acc_total / len(test_loader)
            
            # Scheduler'a test kaybını vererek LR'nin düşürülüp düşürülmeyeceğine karar vermesini sağlıyoruz
            scheduler.step(avg_test_loss)
            
            # Her 10 Epoch'ta bir (veya son epoch'ta) sonuçları ekrana bas
            if epoch % 10 == 0 or epoch == epochs - 1:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch: {epoch:3d} | LR: {current_lr:.5f} | Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.2f}% | Test Loss: {avg_test_loss:.4f} | Test Acc: {avg_test_acc:.2f}%")

        # Eğitilmiş modeli ve ön işlemcileri diske kaydetme
        import joblib
        import os
        
        os.makedirs("saved_models", exist_ok=True)
        torch.save(model.state_dict(), "saved_models/customer_model.pt")
        joblib.dump(le, "saved_models/label_encoder.pkl")
        joblib.dump(encoder, "saved_models/onehot_encoder.pkl")
        joblib.dump(scaler, "saved_models/scaler.pkl")
        print("\nModel ve ön işlemciler 'saved_models' klasörüne başarıyla kaydedildi!")

if __name__ == "__main__":
    main()