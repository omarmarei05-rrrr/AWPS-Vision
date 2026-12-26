# Colab run of AWPS_OCR_with_detector.ipynb, Dec 25 2026

GPU T4. Cells run: section 1, section 2, first cell of section 6, 9.1, 9.2, then see_and_read (the function of 9.3) on 26 photos.
The run used a copy of the notebook with added cells that load the model and photos from Drive. The notebook's own code was not changed.
Not run: sections 3 to 5 and 7 to 8 (they need the 12 in-house photos), and 9.4 (live camera).

## Result
- 26 of 26 photos ran without a program error. After the first photo (50 s, models loading), most took about 0.4 to 2 s (longest 7.5 s).
- 22 photos have the true text. 4 of them were refused as "too blurry". In the other 18, 175 of 206 words were right (85%): Arabic 75 of 86, English 100 of 120. Word order is not counted. This is a small test, not a benchmark.
- The voice file was made for one Arabic sign (ar_006). It was not listened to.

## Problems
- The blur limit (60) refused 4 photos whose text can be read by eye. With the limit at 8, ar_007 and en_008 were read correctly (en_008 without the space), ar_009 (handwriting) partly, and ar_003 was still not trusted.
- Decorative and curved text is often wrong (en_002, en_003).
- Shop signs are called "traffic sign" (ar_001, en_007), a cigar box is called "book" (en_003), and the bottle in en_008 is not detected.
- When the text is in many columns or blocks, the reading order gets mixed (ar_002, en_012).

## Every photo
| Photo | True text | What it said |
|---|---|---|
| ar_001.jpg | بنك ناصر الاجتماعى | I can see a traffic sign with text بنك ناصر الاجتاعى on it |
| ar_002.jpg | NATIONAL GEOGRAPHIC KiDS / موسوعتي الصغيرة / كيف؟ / كيف تصنع المثلجات؟ / كيف تبتلع المكنسة الكهربائية الأتربة؟ / كيف يحافظ الأطفال على توازنهم؟ / كيف تسير القطارات؟ / كيف تحافظ الثلاجة على الطعام باردا؟ / كيف تغير الحرباء لونها؟ / كيف يتذوق اللسان الطعام؟ / كيف تغير أوراق الأشجار ألوانها؟ / دار نهضة مصر | I can see text: كيف تبتلع المكنسة الكهربانية الأتربة؟ تصن المتلجات؟ NATIONAL 0 كيف تسير القطارات؟ GEOGRAPHIC KiDS موسوعةي كيف تحافظ الثلاجة على الصغيرة الطعام باردا؟ كيف تغير الحرباء لونها؟ كيف؟ يتذوق كيف تغير أوراق اللسان الأشجار ألوانها؟ الطعام؟ دار نهضة مصر // I can see a bicycle with text كيف يحافظ الأطفال على توازنهم؟ on it // I can see 2 people |
| ar_003.jpg | ورش كلية الهندسة | The image is too blurry to read. |
| ar_004.jpg | دانون / بدون مواد حافظة / مكونات صناعية / طبيعي | I can see text: إنون بدون مواد مكونات حافظة صنا عية طبيعي |
| ar_005.jpg | احذر / مطب صناعى / بيلاجيو | I can see a traffic sign with text احذر مطب صناعي on it // I can see another traffic sign // There is text I am not confident about. |
| ar_006.jpg | أمامك تحويلة / على بعد / ٢٠٠ متر | I can see a traffic sign with text أمامك تحويلة على بعد ٢٠٠ متر on it |
| ar_007.jpg | اكسسوارات نسائية | The image is too blurry to read. |
| ar_008.jpg | الجهاز المركزي للمحاسبات | I can see a bus with text الجهاز المركزي للمحاسبات ي٥ر ٩٧٣ on it |
| ar_009.jpg | معاطف مريحة / واسعة ذات / خطوط مستقيمة | The image is too blurry to read. |
| ar_010.jpg | المصريين / للأجهزة الكهربائية / 6 سحوبات / 50% / خصم يصل إلى / طول شهر مارس / بمناسبة عيد الأم / الآن فى / كفر الزيات | I can see text: المصريين للأجهزة الكهربائية 6 سحوبات 9% 50 طول شهر مارس خصم يصل إلى بمناسبة عيد الأم الآن كفر الزيات فى |
| book_cover.jpg | not written down | I can see text: Arab Academy for Science, Technology and Maritime Transport College of Engineering and Technology Computer Engineering Department B. Sc. Final Year Project GUIDELENS Presented By: Mariam Ashraf Ahmed Nada Khaled Ahmed Nouran Abdel-Hakim Mahmmoud Yasmin Khaled Ahmed Lamia Khaled Farida Abdel-Baky Supervised By: Assoc. Prof. Mohammed Fathy Emam July 2024 |
| en_001.jpg | 0533740 / KIANDRA | I can see text: KIANDRA |
| en_002.jpg | ESPRESSO / SUPERIOR COFFEE BEER / from the / DARK STAR BREWERY | I can see a bottle with text ASPRESSO the from STAR RK on its label |
| en_003.jpg | Red Dot / TRULY DIFFERENT / CIGARS / Red Dot CIGARS / TRULY DIFFERENT | I can see a book with text RedDot TDTDYODOEEEDEWT CIGARS RedDot CIGARS OOOOOODOOOOOOOO on it |
| en_004.jpg | ALLURE / HOMME / CHANEL / EAU DE TOILETTE | I can see text: ＡＬＬＵＲＥ HOMME CHANEL EAU DE TOILETTE |
| en_005.jpg | AT&T 12:20 AM / Teisha McCall / 21:31 / mute keypad speaker / add call hold contacts / End Call | I can see text: .AT&T 12:20 AM Teisha MeCall 21:31 mute keypad speaker add call hold contacts End Call |
| en_006.jpg | do / not / erase | I can see text: do not erase |
| en_007.jpg | Ben's / Chili Bowl / CH / B | I can see a traffic sign with text Ben's CH Chili Boul B on it |
| en_008.jpg | Lulu B. | The image is too blurry to read. |
| en_009.jpg | adida / adidas / F.F.F. | I can see text: adidas F.F.F. |
| en_010.jpg | 8 / 9 / End of / bus lane / CITY OF / WINCHESTER / TWINNED WITH / GIESSEN, GERMANY / LAON, FRANCE / This Sunday / HAMPSHIRE / FARMERS' / MARKET / This Sunday | I can see a traffic sign with text End of bus lane on it // I can see a traffic sign with text CITY WW W OF HW WINCHESTER on it // I can see a traffic sign with text TWINNED WITH GIESSEN, GERMANY LAON, FRANCE on it // I can see a traffic sign with text This Sunday on it // I can see a traffic sign with text HAMPSHIRE FARMERS MARKET This Sunday on it // I can see 2 cars |
| en_011.jpg | STOP / 4-WAY | I can see a traffic sign with text STOP on it // I can see a traffic sign with text 4-WAY on it |
| en_012.jpg | A / DICTIONARY / of / BULLSHIT* / A / LEXICON OF CORPORATE- / AND OFFICE -SPEAK / DIANE LAW / *Bullshit noun 1. impenetrable, meaningless / gibberish, verb 2. to bamboozle, to speak lies / or gobbledygook. interjection 3. (used esp. to / deliver a value judgement). | I can see text: A DICTIONARY of BULLSHIT A LEXICON OF CORPORATE- AND OFFICE-SPEAK DIANE LAW *Bullshit noun 1, impenetrable, meaningless or gobbledygook. interjection 3. (used esp. to gibberish. verb 2. to bamboozle, to speak lies deliver a value judgement). |
| nasheed_clean.png | not written down | I can see text: إهداء جروب اللغة العربية للمرحلة الابتدائية الأستاذ أحمد بدير عبد العاطي أسلمي يا مصر إنني الفدا ذي يدي إن مدت الدنيا يدا أبدا لن تستكيني أبدا إنني أرجو مع اليوم غدا ومعي قلبي وعزمي للجهاد ولقلبي أنت بعد الدين دين لك يا مصر السلامة وسلاما يا بلادي إن رمى الدهر سهامه أتقيها بفؤادي وأسلمي في كل حين |
| nasheed_clean_background.png | not written down | I can see text: إهداء جروب اللغة العربية للمرحلة الابتدائية الأستاذ أحمد بدير عبد العاطي أسلمي يا مصر إنني الفدا ذي يدي إن مدت الدنيا يدا أبدا لن تستكيني أبدا إني أرجو مع اليوم غدا ومعي قلبي وعزمي للجهاد ولقلبي أنت بعد الدين دين لك يا مصر السلامة وسلاما يا بلادي إن رمى الدهر سهامه أتقيها بفؤادي وأسلمي في كل حين |
| nasheed_eslamy_ya_masr.png | not written down | There is text I am not confident about. |
