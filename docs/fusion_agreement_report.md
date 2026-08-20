# Concordância de fusão — Agente 1 vs. harmonia de Aschmann

Pipeline avaliada: **v6**. Gabarito: *Chronology of the Four Gospels*, Rick Aschmann (16-nov-2021), extraído por `scripts/aschmann_harmony.py`.

Duas perícopes devem ser fundidas quando a harmonia coloca parte de ambas na mesma linha de evento. Somente referências `plain` contam — as marcadas `paren` e `bracket` são, na notação de Aschmann, o oposto de um paralelo. Um par só é julgado quando ambas as perícopes aparecem na harmonia.

## Nível par (Mateus, secundária)

| Métrica | Valor |
| :-- | --: |
| Perícopes do corpus presentes na harmonia | 91/91 |
| Pares no gabarito | 76 |
| Pares produzidos pela pipeline | 40 |
| Verdadeiros positivos | 38 |
| Falsos positivos | 2 |
| Falsos negativos | 38 |
| Não julgáveis | 0 |
| **Precisão** | **0.9500** |
| **Recall** | **0.5000** |
| **F1** | **0.6552** |

## Nível perícope secundária

Das 59 perícopes secundárias que a harmonia funde com Mateus, a pipeline fundiu 37 e deixou 22 como evento autônomo (recall = 0.6271).

## Por fonte

| Fonte | TP | FP | FN | Precisão | Recall | F1 |
| :-- | --: | --: | --: | --: | --: | --: |
| mark | 19 | 1 | 12 | 0.9500 | 0.6129 | 0.7451 |
| luke | 13 | 1 | 14 | 0.9286 | 0.4815 | 0.6341 |
| john | 6 | 0 | 12 | 1.0000 | 0.3333 | 0.5000 |

## Falsos negativos (38)

| Âncora em Mateus | Perícope não fundida | Evento em Aschmann | Também no buffer? |
| :-- | :-- | :-- | :-: |
| `matthew-21-1-21-11` | `luke-19-29-19-36` | Sunday† Jesus sends for the donkey’s colt | sim |
| `matthew-21-12-21-16` | `mark-11-12-11-25` | Jesus clears the temple | — |
| `matthew-21-23-21-46` | `luke-20-1-20-8` | mornin g † The authority of Jesus questioned | sim |
| `matthew-21-23-21-46` | `mark-11-27-11-33` | mornin g † The authority of Jesus questioned | sim |
| `matthew-21-23-21-46` | `mark-12-1-12-12` | Parable of the tenants | sim |
| `matthew-22-15-22-22` | `luke-20-20-20-26` | Question about taxes | sim |
| `matthew-22-34-22-46` | `luke-20-27-20-44` | The greatest commandment | — |
| `matthew-22-34-22-46` | `mark-12-28-12-34` | The greatest commandment | sim |
| `matthew-22-34-22-46` | `mark-12-35-12-44` | Whose son is the Christ ? | sim |
| `matthew-23-1-23-39` | `luke-20-45-21-4` | Jesus condemns pride | sim |
| `matthew-24-1-25-46` | `luke-21-5-21-38` | Teaching The temple will be destroyed | sim |
| `matthew-26-17-26-19` | `luke-22-7-22-38` | Thursday Preparations for t he Lord’s Supper | — |
| `matthew-26-20-26-25` | `john-13-1-13-20` | Passover Jesus talks about his betrayer | sim |
| `matthew-26-20-26-25` | `john-13-21-13-30` | Passover Jesus talks about his betrayer | sim |
| `matthew-26-26-26-29` | `luke-22-7-22-38` | Institution of the Supper: the bread | — |
| `matthew-26-3-26-5` | `luke-22-1-22-6` | The plot against Jesus | sim |
| `matthew-26-3-26-5` | `mark-14-1-14-2` | The plot against Jesus | sim |
| `matthew-26-30-26-35` | `john-13-31-16-33` | They go out to the Mount of Olives | sim |
| `matthew-26-30-26-35` | `luke-22-39-22-46` | They go out to the Mount of Olives | sim |
| `matthew-26-36-26-46` | `john-18-1-18-14` | In They arrive at Gethsemane | sim |
| `matthew-26-57-26-68` | `john-18-15-18-18` | Jewish Peter follows into the courtyard | sim |
| `matthew-26-57-26-68` | `luke-22-54-22-62` | Trial To Annas’ and Caiaphas’ house | — |
| `matthew-26-57-26-68` | `luke-22-63-22-65` | The y beat and mock Jesus | sim |
| `matthew-26-69-26-75` | `john-18-15-18-18` | Authorities Peter denies Jesus the first time | sim |
| `matthew-27-1-27-10` | `john-18-28-19-18` | Trial before Before Pilate | sim |
| `matthew-27-1-27-10` | `luke-22-66-22-71` | Friday † , The Sanhedrin condemns Jesus | sim |
| `matthew-27-1-27-10` | `luke-23-1-23-25` | Trial before Before Pilate | sim |
| `matthew-27-1-27-10` | `mark-15-1-15-5` | Friday † , The Sanhedrin condemns Jesus | sim |
| `matthew-27-11-27-30` | `mark-15-1-15-5` | Pilate Pilate interrogates Jesus | sim |
| `matthew-27-11-27-30` | `mark-15-16-15-20` | Crown of thorns | sim |
| `matthew-27-11-27-30` | `mark-15-6-15-15` | Jesus or Barrabas | sim |
| `matthew-27-31-27-56` | `john-18-28-19-18` | They lead him out to crucify him | sim |
| `matthew-27-31-27-56` | `john-19-19-19-22` | The written notice above his head | sim |
| `matthew-27-31-27-56` | `john-19-23-19-24` | they cast lots for his clothes | sim |
| `matthew-27-31-27-56` | `john-19-25-19-30` | “I am thirsty” | sim |
| `matthew-27-31-27-56` | `mark-15-16-15-20` | They lead him out to crucify him | sim |
| `matthew-27-31-27-56` | `mark-15-40-15-47` | The women and his followers | — |
| `matthew-28-1-28-10` | `john-20-1-20-18` | The women go to the tomb | sim |

## Falsos positivos (2)

| Âncora em Mateus | Perícope fundida sem apoio na harmonia |
| :-- | :-- |
| `matthew-28-11-28-15` | `luke-24-1-24-12` |
| `matthew-28-11-28-15` | `mark-16-1-16-8` |

---

Gerado por `scripts/fusion_agreement.py`.
