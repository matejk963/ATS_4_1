# Idea
Given the possibility of vast number of combination the generation process of all features from scratch for given combination is wastefull, slow and computationaly expensive because many features are recreating in combinations.
Here is defined optimized system that take advantage of identifiacton of unique parameters that can serve as building blocks for other parateres where these unique parameters will suffice to generate once, temporarily store and then call and reuse as either input feature of for their face value.
In the process we want to keep GPU parallel processing and adapt the optimized pipeline for use of GPU processing capabilities. The tools neccesary are already developed in legacy project. User will later specify which parts to reuse as each part of generation process will be later planed out in more detail.


# General outline
Optimized pipeline will be divided to generation process (GP).
GPs identified:
1.  Candles
2.  ATR
3.  MA_lines
4.  MACD_lines
5.  MACD_lines_candles
6.  MACD_signal
7.  MACD_hist
8.  Swing points
9.  Price position
10. Norm MACD/MACD_hist
11. Bias classification
12. Trading signal
13. TP ratio
14. SL/TP values

## Candles

Candles will be generated for all unique candle granularities.
Type of candles:
    - Standard OHLC (historical) candles
    - Realtime OHLC candles
        - Continously developing candles for each tick

## ATR

Generation of ATR for unique combinations of candle granularities and ATR lookbacks.
Will be using standard and realtime candles for given granularity

## MA_line

For all combinations of unique values of se and le from all initial macd params and candle granularities. In standard MACD se and le lines are fundamentaly the same just for different lookback value, thus they can be generated in advance as standalone features.

## MACD_line

Here the generated MA_lines will be simply substracted for a unique cobinations of se and le from all the macd params and candle candle granularities.

## MACD_lines_candles

For the each combination of se and le from macd params and candle granularity the historical and realtime candles will be computed. Term candles might be a bit misleading what is really neccessary is to get a close (last) value for a MACD_line (se_le) and given candle granularity, that is the historical "candle". Realtime will simply be MACD_line value in each tick.

## MACD_signal

For a signal and candle granularities combo the MACD_line_candles will be processed for its signal value to produce signal line.

## MACD_hist

For every input macd param the corresponding MACD_line and MACD_signal lines will be substracted to produce MACD_hist.

## Swing points

Generate swing points for given swing candle granularity.

## Price position

Each swing points (for given swing granularity) in combination with price generate the price position.

## Norm MACD/MACD_hist

MACD_line/MACD_hist normalized by ATR so its all unique combinations of MACD params, ATR lookbacks and candle granularities.

## Bias classifiction

Bias identification for all unique norm MACD/MACD_hist and bias thresholds input parameters.

## Trading signal

Combinaing Bias classifications, price positions and price thresholds input parameters price position feature will be generated.

## TL ratio

Generate TL ratio from cobinations of SL ratio and SL/TP ratio.

## SL/TL values

Generate Stop loss and Take profit from combinations of SL ratio, TP ratio and ATR.





