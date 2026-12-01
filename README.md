# Detecção de fraude em cartão de crédito
 
Projeto de classificação com dados reais de transações de cartão: do tratamento do desbalanceamento à explicação do modelo com SHAP.
 
- Notebook: [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb)
- Base: [`creditcard.csv`](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), lida direto pelo link com `pd.read_csv` (não está no repositório por causa do limite de 100 MB do GitHub)
- Como rodar: abra no Google Colab (ou `pip install -r requirements.txt` e rode local) e execute as células em ordem.
## 1. O problema e por que o desbalanceamento muda a avaliação
 
A base tem 284.807 transações, e só cerca de 0,17% são fraude. Um modelo que responde "não é fraude" para tudo acerta cerca de 99,8% e não encontra nenhuma fraude. Por isso a acurácia não serve aqui, e as métricas olham a **classe de fraude**:
 
- **Recall:** das fraudes reais, quantas o modelo encontrou.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo fraude.
- **F1:** equilíbrio entre as duas.
A curva Precisão × Recall é a mais informativa, porque não é inflada pela enorme quantidade de normais.
 
## 2. Preparação dos dados
 
- `Amount_log = np.log1p(Amount)` para reduzir a assimetria do valor.
- `StandardScaler` em `Time` e `Amount_log` (`V1`–`V28` já vêm do PCA).
- Divisão 80/20 com `stratify=y`, mantendo a proporção de fraudes no treino e no teste.
- O scaler é ajustado só no treino; no ajuste final ele fica dentro de um `Pipeline`, para ser reaprendido em cada fold da validação cruzada.
## 3. Comparação entre os modelos (classe de fraude, conjunto de teste, limiar 0,5)
 
> Preencha com os números da tabela gerada no notebook (seção 4) depois de rodar.
 
| Modelo | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| Regressão Logística (baseline) | _ | _ | _ | _ |
| Random Forest (`class_weight='balanced'`) | _ | _ | _ | _ |
| XGBoost (`scale_pos_weight`) | _ | _ | _ | _ |
 
Comentário: _escreva aqui qual modelo ganhou, em qual métrica e o que isso significa._
 
## 4. Limiar de decisão e SHAP
 
- **Limiar:** o notebook varre limiares de 0,1 a 0,9 com validação cruzada no treino e compara 0,5 com 0,3 no teste. Resultado: _recall X → Y, precisão X → Y ao baixar para 0,3._ Limiar escolhido: _..._, porque _..._.
- **SHAP:** _quais variáveis mais pesaram (ex.: V14, V4, V12...), em que direção, e o que a explicação de uma fraude individual mostrou._ As variáveis `V1`–`V28` vêm de PCA, então indicam quais componentes pesaram, não um significado de negócio direto.
## 5. O que mudei em relação à Expert
 
_Escreva com suas palavras. Sugestões de mudanças já presentes no notebook:_
 
- Limiar escolhido por validação cruzada no treino, sem olhar o teste.
- Pipeline com XGBoost (e não só um modelo avulso) e GridSearchCV pelo recall, registrando também precisão e F1.
- Gráfico de métricas × limiar.
- SHAP com amostra que inclui todas as fraudes do teste e explicação local de uma fraude.
## Estrutura do repositório
 
```
.
├── deteccao_fraude_cartao.ipynb   # notebook com as saídas salvas
├── README.md
├── requirements.txt
└── .gitignore
```
