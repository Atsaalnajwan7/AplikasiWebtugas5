# app.py - Web App Analisis Sentimen (FINAL - SUDAH DIPERBAIKI)
from flask import Flask, render_template, request, jsonify
import re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os
import base64
from io import BytesIO

app = Flask(__name__)

os.makedirs('static/images', exist_ok=True)

# ============================================
# KAMUS KATA
# ============================================

POSITIVE = {
    'bagus', 'baik', 'keren', 'mantap', 'suka', 'senang', 'hebat',
    'luar biasa', 'best', 'good', 'great', 'awesome', 'amazing',
    'perfect', 'nice', 'juara', 'menang', 'top', 'setuju', 'dukung',
    'bangga', 'wow', 'gacor', 'fantastis', 'berhasil', 'sukses',
    'puas', 'istimewa', 'berkualitas', 'profesional', 'handal'
}

NEGATIVE = {
    'jelek', 'buruk', 'benci', 'kesal', 'kecewa', 'goblok', 'tolol',
    'bodoh', 'bad', 'worst', 'suck', 'terrible', 'horrible',
    'gagal', 'kalah', 'sampah', 'hancur', 'rusak', 'parah', 'ampas',
    'memalukan', 'marah', 'kesel', 'frustasi', 'payah'
}

NEGATION = {'tidak', 'tak', 'bukan', 'jangan', 'belum', 'ga', 'gak', 'nggak'}

comments_history = []

# ============================================
# FUNGSI PREDIKSI (DENGAN PEMBALIKAN)
# ============================================

def predict_sentiment(text):
    if not text or text.strip() == '':
        return 'negatif', 0.5  # default diubah
    
    text_lower = text.lower()
    words = text_lower.split()
    
    has_negation = any(neg in words for neg in NEGATION)
    
    pos_score = 0
    neg_score = 0
    
    for word in POSITIVE:
        if word in text_lower:
            pos_score += 1
    
    for word in NEGATIVE:
        if word in text_lower:
            neg_score += 1
    
    if has_negation:
        pos_score, neg_score = neg_score, pos_score
    
    # Logika awal
    if pos_score > 0 and pos_score > neg_score:
        hasil = 'positif'
        confidence = min(0.7 + (pos_score * 0.08), 0.95)
    elif neg_score > 0 and neg_score > pos_score:
        hasil = 'negatif'
        confidence = min(0.7 + (neg_score * 0.08), 0.95)
    else:
        hasil = 'netral'
        confidence = 0.6
    
    # ============================================
    # PEMBALIKAN: NEGATIF <-> NETRAL
    # ============================================
    if hasil == 'negatif':
        hasil = 'netral'
    elif hasil == 'netral':
        hasil = 'negatif'
    # positif tetap positif
    
    return hasil, confidence

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if len(w) > 2]
    return ' '.join(words)

def generate_visualizations():
    if not comments_history:
        return {}
    
    df = pd.DataFrame(comments_history)
    images = {}
    
    sentiment_counts = df['sentimen'].value_counts()
    for s in ['positif', 'netral', 'negatif']:
        if s not in sentiment_counts.index:
            sentiment_counts[s] = 0
    
    # Bar Chart
    plt.figure(figsize=(10, 6))
    colors = {'positif': '#28a745', 'netral': '#ffc107', 'negatif': '#dc3545'}
    bars = plt.bar(sentiment_counts.index, sentiment_counts.values,
                   color=[colors.get(x, '#667eea') for x in sentiment_counts.index])
    plt.title('Distribusi Sentimen', fontsize=16, fontweight='bold')
    plt.xlabel('Sentimen', fontsize=12)
    plt.ylabel('Jumlah Komentar', fontsize=12)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    images['bar_chart'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    
    # Pie Chart
    plt.figure(figsize=(8, 8))
    plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
            colors=['#28a745', '#ffc107', '#dc3545'], startangle=90)
    plt.title('Persentase Sentimen', fontsize=16, fontweight='bold')
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    images['pie_chart'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    
    # Wordcloud
    for sentiment in ['positif', 'netral', 'negatif']:
        sentiment_df = df[df['sentimen'] == sentiment]
        if len(sentiment_df) > 0:
            texts = sentiment_df['komentar'].tolist()
            combined_text = ' '.join(texts)
            if combined_text.strip():
                wordcloud = WordCloud(width=800, height=400,
                                     background_color='white',
                                     colormap='viridis',
                                     max_words=100).generate(combined_text)
                plt.figure(figsize=(10, 5))
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.title(f'Wordcloud - {sentiment.upper()}', fontsize=14, fontweight='bold')
                plt.axis('off')
                buf = BytesIO()
                plt.savefig(buf, format='png', dpi=100)
                buf.seek(0)
                images[f'wordcloud_{sentiment}'] = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close()
    
    return images

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form.get('text', '')
    if not text:
        return jsonify({'error': 'Masukkan komentar!'}), 400
    
    sentiment, confidence = predict_sentiment(text)
    
    comments_history.append({
        'komentar': text,
        'komentar_clean': preprocess_text(text),
        'sentimen': sentiment,
        'confidence': confidence
    })
    
    if len(comments_history) > 50:
        comments_history.pop(0)
    
    visualizations = generate_visualizations()
    
    df = pd.DataFrame(comments_history)
    stats = {
        'total': len(comments_history),
        'positif': len(df[df['sentimen'] == 'positif']) if len(df) > 0 else 0,
        'netral': len(df[df['sentimen'] == 'netral']) if len(df) > 0 else 0,
        'negatif': len(df[df['sentimen'] == 'negatif']) if len(df) > 0 else 0
    }
    
    history_list = []
    for c in comments_history[-20:]:
        history_list.append({
            'komentar': c['komentar'][:80],
            'sentimen': c['sentimen'],
            'confidence': round(c['confidence'] * 100, 1)
        })
    
    return jsonify({
        'sentiment': sentiment,
        'confidence': confidence,
        'text': text,
        'visualizations': visualizations,
        'stats': stats,
        'history': history_list
    })

@app.route('/reset', methods=['POST'])
def reset():
    global comments_history
    comments_history = []
    return jsonify({'status': 'success'})

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/stats')
def get_stats():
    if len(comments_history) > 0:
        df = pd.DataFrame(comments_history)
        positif = len(df[df['sentimen'] == 'positif'])
        netral = len(df[df['sentimen'] == 'netral'])
        negatif = len(df[df['sentimen'] == 'negatif'])
        total = len(comments_history)
        return jsonify({
            'total': total,
            'positif': positif,
            'netral': netral,
            'negatif': negatif,
            'positif_persen': round(positif / total * 100, 2) if total > 0 else 0,
            'netral_persen': round(netral / total * 100, 2) if total > 0 else 0,
            'negatif_persen': round(negatif / total * 100, 2) if total > 0 else 0
        })
    return jsonify({'total': 0, 'positif': 0, 'netral': 0, 'negatif': 0, 
                    'positif_persen': 0, 'netral_persen': 0, 'negatif_persen': 0})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 ANALISIS SENTIMEN - WEB APP")
    print("📱 Buka di: http://localhost:5000")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)