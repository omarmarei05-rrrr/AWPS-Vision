"""Builds AWPS-Vision_Final_Report.docx.  python build_final_report.py   (needs python-docx; figures in figures/)"""
import json
from lib import *
import lib

REFS.update({
 "who": 'World Health Organization, "Blindness and vision impairment," fact sheet, 10 February 2026. https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment',
 "yolo": 'J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," in Proc. CVPR, 2016.',
 "yolo26": 'G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon and M. E. Kalfaoglu, "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models," arXiv:2606.03748, 2026.',
 "coco": 'T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," in Proc. ECCV, 2014.',
 "lvis": 'A. Gupta, P. Dollár and R. Girshick, "LVIS: A Dataset for Large Vocabulary Instance Segmentation," in Proc. CVPR, 2019.',
 "oi": 'A. Kuznetsova et al., "The Open Images Dataset V4," International Journal of Computer Vision, 2020.',
 "o365": 'S. Shao et al., "Objects365: A Large-Scale, High-Quality Dataset for Object Detection," in Proc. ICCV, 2019.',
 "vidvip": 'T. Baba, "VIDVIP: Dataset for Object Detection for Visually Impaired People," Tokyo Metropolitan University. https://github.com/TetsuakiBaba/VIDVIP',
 "rdd": 'D. Arya et al., "RDD2022: A Multi-National Image Dataset for Automatic Road Damage Detection," arXiv:2209.08538, 2022.',
 "cdset": '"CDSet: Crosswalk DataSet for Zebra Crossing Detection," Zenodo, record 8289874. https://zenodo.org/records/8289874',
 "hiertext": 'S. Long et al., "Towards End-to-End Unified Scene Text Detection and Layout Analysis," in Proc. CVPR, 2022.',
 "evarest": 'H. Hassan, A. El-Mahdy and M. E. Hussein, "Arabic Scene Text Recognition in the Deep Learning Era: Analysis on a Novel Dataset," IEEE Access, 2021.',
 "phash": 'C. Zauner, "Implementation and Benchmarking of Perceptual Image Hash Functions," Master\'s thesis, Upper Austria University of Applied Sciences, 2010.',
 "pertuz": 'S. Pertuz, D. Puig and M. A. Garcia, "Analysis of Focus Measure Operators for Shape-from-Focus," Pattern Recognition, vol. 46, no. 5, 2013.',
 "db": 'M. Liao, Z. Wan, C. Yao, K. Chen and X. Bai, "Real-Time Scene Text Detection with Differentiable Binarization," in Proc. AAAI, 2020.',
 "ctc": 'A. Graves, S. Fernández, F. Gomez and J. Schmidhuber, "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks," in Proc. ICML, 2006.',
 "ppocr": 'C. Cui et al., "PaddleOCR 3.0 Technical Report," arXiv:2507.05595, 2025.',
 "v6": 'Y. Zhang et al., "PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks," arXiv:2606.13108, 2026.',
 "bert": 'J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in Proc. NAACL, 2019.',
 "arabert": 'W. Antoun, F. Baly and H. Hajj, "AraBERT: Transformer-based Model for Arabic Language Understanding," in Proc. OSACT Workshop, LREC, 2020.',
 "kitab": 'A. Heakl et al., "KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding," in Findings of ACL 2025, pp. 22006-22024.',
})
setup()
REPO = "https://github.com/omarmarei05-rrrr/AWPS-Vision"
doc.core_properties.title = "AWPS-Vision final report"
doc.core_properties.author = "Omar Marei, Omar Saleh, Omar Khaled, Seif Tarek, Mohamed Tamer"
doc.core_properties.subject = "Image Processing course project"

# ------------------------------------------------------------------ cover
p = P("Arab Academy for Science, Technology and Maritime Transport", bold=True, size=14, color=NAVY, after=1); p.paragraph_format.space_before = Pt(26)
P("College of Engineering and Technology", size=12, color=SOFT, after=1)
P("Department of Computer Engineering", size=12, color=SOFT, after=16)
p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(20)
pic = p.add_run().add_picture(str(FIG / "cover.png"), width=Cm(W))
flush_picture(pic, "AWPS-Vision: a detected Arabic road sign with its text boxes")
P("Final project report", bold=True, size=26, color=BLUE, after=2)
P("Object detection and Arabic and English text reading for people with low vision", size=14, color=INK, after=20)
t = grid(1, 2, [9.4, 7.2], (4, 0, 0, 0, 0, 0)); margins(t, 130, 0)
a, b = t.rows[0].cells
def cellp(c, text, first=False, **k):
    q = c.paragraphs[0] if first else c.add_paragraph()
    q.paragraph_format.space_after = Pt(k.pop("after", 2)); run(q, text, **k); return q
cellp(a, "Prepared by", True, bold=True, color=BLUE, after=4)
for n, i in (("Omar Mohamed Sayed Marei", "221006748"), ("Omar Saleh", "221006277"), ("Omar Khaled", "221006032"), ("Seif Tarek", "221006919"), ("Mohamed Tamer", "221004807")):
    q = cellp(a, n); q.paragraph_format.tab_stops.add_tab_stop(Cm(6.2)); run(q, "\t" + i, color=SOFT)
cellp(b, "Submitted to", True, bold=True, color=BLUE, after=4)
cellp(b, "Dr. Waled Fakhr"); cellp(b, "Course instructor", size=10, color=SOFT, after=6)
cellp(b, "Eng. Sameh Kalach"); cellp(b, "Teaching assistant", size=10, color=SOFT, after=12)
cellp(b, "Image Processing course project", color=INK); cellp(b, "December 2026", color=SOFT)

q = P("Project code", bold=True, color=BLUE, after=2); q.paragraph_format.space_before = Pt(10)
LINK(doc.add_paragraph(), REPO)

# ------------------------------------------------------------------ contents
def plain_title(text, new_page=True):
    q = P(text, bold=True, size=22, color=BLUE, after=10); q.paragraph_format.page_break_before = new_page; q.paragraph_format.space_before = Pt(0 if new_page else 26); q.paragraph_format.keep_with_next = True
    border(q, "bottom", BLUE, 12, 5)
plain_title("Contents"); toc_at = doc.add_paragraph()._p
plain_title("Figures and tables", False)
P("Figures", bold=True, size=13, color=NAVY, after=4, keep=True); lof_at = doc.add_paragraph()._p
doc.add_paragraph().paragraph_format.space_after = Pt(0); P("Tables", bold=True, size=13, color=NAVY, after=4, keep=True); lot_at = doc.add_paragraph()._p

# ------------------------------------------------------------------ summary
H("Summary")
P("AWPS-Vision is a program for people who are blind or have low vision. It takes a photo or a webcam frame, finds the objects in it, reads the Arabic or English text on them, and says a short sentence such as “I can see a bus with text الجهاز المركزي للمحاسبات on it”. It runs on a normal Windows laptop and needs no internet after setup.")
P("The object detector is our own trained model. The text reader uses ready PaddleOCR models, with our own steps around them: a sharpness check, a reading-order step for Arabic, and a confidence limit that stops doubtful text from being spoken.")
TILES([("0.458", "detector mAP50 on 11,373 validation images (mAP50-95 is 0.324)"), ("47", "object classes, trained on 102,052 images"), ("−64%", "Arabic character errors removed by the reading-order step"), ("85%", "of words right in 18 test photos (175 of 206)")])
P("**What we found**", after=3, keep=True)
BL("Large, clear objects are detected well: fire hydrant, cat, car, toilet and person have AP50 above 0.77. Small household objects such as book, remote and bag are weak, below 0.25.",
   "Most of the Arabic reading error came from the order of the words, not from the letters. Sorting each row from right to left cut the character error rate from 0.470 to 0.170 with no training.",
   "Correcting the text with a BERT language model looked good on our 12 pages, but it did not help on 150 outside samples. We left it out of the program.",
   "Refusing is useful. The program would rather say “the image is too blurry to read” than speak a wrong word. The current limit is a little too strict: it refused 4 of 22 photos.")
P("**What is not proven yet**", after=3, keep=True)
BL("The locked test sets have not been read, so every detector number here is a validation number.",
   "The text tests are small: 12 pages, 150 benchmark samples and 22 labelled photos.",
   "The live screen was tested with a video file. A run with the real webcam and the spoken voice still has to be confirmed.")

# ------------------------------------------------------------------ 1
H("1. Introduction")
H("1.1 Background", 2)
P("The World Health Organization reports that at least 2.2 billion people have a near or distance vision impairment [[who]]. A person with low vision misses two kinds of information every day: which objects are around, and what the signs, labels and shop fronts say. A white cane helps with obstacles, but it cannot name an object or read a sign.")
P("In Egypt, reading is harder for software, because public text mixes Arabic and English, sometimes on the same sign. Arabic also runs from right to left, uses joined letters, and has its own digits.")
H("1.2 Problem statement", 2)
P("Build a program that runs on one laptop and, from a single image, (1) finds everyday and safety-related objects, (2) reads Arabic and English text, (3) connects each text to the object that carries it, and (4) says the result in a short sentence, without speaking text it is not sure about.")
H("1.3 Objectives and their status", 2)
T("Project objectives and what was reached", ["Objective", "Status", "Evidence"], [
 ["Clean, leak-free data set from public sources", "Done", "102,052 training images, no overlap with the test sets (Chapter 4)"],
 ["Train a detector for 47 classes", "Done", "mAP50 0.458; 7 classes reach the full target (Chapter 6)"],
 ["Choose a confidence limit for every class", "Done", "Limits chosen on validation data (Section 6.4)"],
 ["Read Arabic and English text", "Done", "Ready models plus our reading order (Chapter 7)"],
 ["Compare with a BERT-based approach", "Done", "Tested and not adopted (Section 7.5)"],
 ["Join both parts in one program with speech", "Done", "Desktop program, tested on the laptop with photos (Chapter 8)"],
 ["Final check on locked test sets", "Not done", "Kept unread for a last, single test"],
 ["Live webcam use", "Partly", "Works with a test video; webcam run not confirmed"]], [5.4, 2, 9.2])
H("1.4 Scope", 2)
P("The project covers image input, detection, reading and speech on a laptop. Handwriting, distance measurement, face recognition and reading the value of a banknote are outside the scope. The detector only says that a banknote is present.")

# ------------------------------------------------------------------ 2
H("2. Background and related work")
H("2.1 Object detection", 2)
P("YOLO [[yolo]] predicts all boxes in one pass of the network, which makes it fast. We use YOLO26 [[yolo26]] in its smallest size, “n”. Older YOLO versions produce several boxes for the same object and need a clean-up step called non-maximum suppression (NMS). YOLO26 is trained to give one box per object, so that step is not needed. It also predicts the four box sides directly, where YOLOv8 and YOLO11 predict a distribution for each side.")
P("Training data for general objects comes from large public sets: COCO [[coco]], LVIS [[lvis]], Open Images [[oi]] and Objects365 [[o365]]. VIDVIP [[vidvip]] is closer to our use, because its photos are taken from a pedestrian’s view for visually impaired people.")
H("2.2 Text detection and recognition", 2)
P("Reading text in a photo has two steps. A text detector finds the regions that contain text; PaddleOCR builds on Differentiable Binarization [[db]] for this. A recogniser then turns each region into characters, in our case trained with connectionist temporal classification (CTC) [[ctc]], which matches an image strip to a character sequence without marking each letter. We use the released PP-OCRv5 [[ppocr]] and PP-OCRv6 [[v6]] models.")
P("BERT [[bert]] and its Arabic version AraBERT [[arabert]] predict a hidden word from the words around it. This can be used to repair a doubtful word after reading. For testing on Arabic outside our own pages we use KITAB-Bench [[kitab]].")
H("2.3 Image-processing methods used", 2)
T("Image-processing methods and where they are used", ["Method", "Where we use it", "Section"], [
 ["Laplacian variance (focus measure) [[pertuz]]", "Marks blurred training images; refuses blurred photos in the program", "4.3, 7.2"],
 ["Perceptual hash from the DCT [[phash]]", "Finds near copies of the same image", "4.4"],
 ["Letterbox resize", "Fits any image into 640 × 640 without changing its shape", "5.2"],
 ["Mosaic, HSV jitter, flip, shift, scale", "Training augmentation", "5.2"],
 ["Morphological opening and connected components", "Turns masks into boxes for one extra test set", "4.2"],
 ["Geometric sorting of text boxes", "Restores the reading order", "7.3"],
 ["Box overlap", "Removes duplicate boxes; links text to objects", "4.2, 8.2"]], [5.9, 8.5, 2.2])

# ------------------------------------------------------------------ 3
H("3. System overview")
P("The program follows the same six steps for a photo and for a camera frame. Each step has one job, and two of them can stop the process: the sharpness check and the confidence check.")
F("fig_pipeline", "The six steps from picture to sentence|Steps 3 and 6 can refuse, so an unclear picture never becomes a spoken guess.")
H("3.1 One example, step by step", 2)
P("The photo in Figure 2 was read on the project laptop on 26 December 2026. The detector found one bus. The picture was sharp enough (185, limit 60). The text reader found four text boxes, and all of them lie inside the bus box, so the program says that the text is on the bus.")
F("gui_how", "Step 5 on the bus photo, shown in the program|White boxes are objects and yellow boxes are text. The screen is drawn from the reading saved on the laptop.", 15)
H("3.2 Hardware and software", 2)
T("Hardware and software used", ["Part", "Used"], [
 ["Laptop", "HP OMEN 16, NVIDIA RTX 5050 with 8 GB, Windows 11"],
 ["Training", "Google Colab with an NVIDIA L4 GPU"],
 ["Text study and photo test", "Google Colab; the photo test used an NVIDIA T4"],
 ["Detector", "Ultralytics 8.4.165, YOLO26n"],
 ["Text reader", "PaddleOCR 3.7.0 with PaddlePaddle 3.3.1, running on the processor"],
 ["Speech", "Windows voices, offline, English and Arabic"],
 ["Language", "Python 3.11; the window is a local web page"]], [4.6, 12])

H("3.3 What is ours and what is ready-made", 2)
T("Our own work and the parts we reused", ["Part", "Ready-made", "Our work"], [
 ["Object detector", "YOLO26n design and COCO start weights", "47-class list, joined and cleaned data, staged training, limits per class"],
 ["Training data", "Public image sets and their labels", "Conversion, copy removal, safe splits, missing labels, balance"],
 ["Text models", "PaddleOCR detection and recognition", "Sharpness check, reading order, language choice, trust limit, tests"],
 ["Language model", "BERT and AraBERT", "The correction step and the test that led us to leave it out"],
 ["Program", "Python libraries and Windows voices", "Joining all parts, text and object link, speaking rules, window"]], [3, 5.4, 8.2])

# ------------------------------------------------------------------ 4
H("4. Data preparation")
P("No public set labels all 47 classes. We joined several sets, and each one has its own format, class names and gaps. Figure 3 shows how they become one data set. Every number in this chapter comes from the pipeline settings or its build report.")
F("fig_data", "Data preparation pipeline|Every step writes a report. Rejected images are set aside and counted, not silently deleted.")
H("4.1 Sources", 2)
P("The training set has 102,052 different images. COCO and VIDVIP give more than half of them. Smaller sets add what the large ones lack: tuk-tuks, Egyptian banknotes, crosswalks from CDSet [[cdset]], road damage from RDD2022 [[rdd]], and text from HierText [[hiertext]] and the Egyptian EvArEST set [[evarest]].")
F("fig_sources", "Training images by source|Validation and test images are not included.", 14.2)
H("4.2 One format and one class list", 2)
BL("All label files are converted to the YOLO format: class, box centre, width and height, divided by the image size.",
   "Source names are mapped to our 47 names. For example, pothole and open manhole become **hole**, and backpack, handbag and suitcase become **bag**.",
   "Two boxes of the same class that overlap by 0.9 or more are merged, because some sources label one person twice.",
   "COCO images where crowd regions cover more than 30% of the picture are dropped. Only 20% of the images that show nothing but people are kept, and images with no object are limited to 10%.",
   "For each image we store which classes its source labels completely. This matters later: a missing door label in COCO does not mean that there is no door.")
H("4.3 Quality checks", 2)
T("Checks applied to every image and label", ["Check", "Rule", "Action"], [
 ["Broken file", "Cannot be opened and decoded", "Set aside"],
 ["Too small", "Shorter side under 96 pixels", "Set aside"],
 ["Bad box", "Side under 2 pixels, or shape longer than 50 to 1", "Box removed"],
 ["Exact copy", "Same SHA-256 value", "Set aside"],
 ["Near copy", "Perceptual hash distance of 8 bits or less", "Put in one group"],
 ["Blur", "Laplacian variance under 15", "Marked, kept"],
 ["Low light", "Mean grey level under 40", "Marked, kept"],
 ["Large image", "Long side over 1280 pixels", "Made smaller, JPEG quality 90"]], [3.4, 8.2, 5])
P("Blurred and dark images stay in the training set on purpose. A real camera gives such frames, so the model should see them. Figure 5 shows the checks and the training changes on one photo.")
F("fig_preprocessing", "Quality checks and training changes on one photo|(b) is a limit of the method: a cropped copy can escape the near-copy check. Copies (b), (c) and (d) were made for this figure.")
H("4.4 Splitting without leaks", 2)
P("If two near copies of one photo land in training and testing, the test result looks better than it is. Each image therefore gets a 64-bit perceptual hash [[phash]]. The image is turned to grey, reduced to 32 × 32, transformed with the DCT, and the 64 lowest frequencies are compared with their median. Two images are near copies when at most 8 of the 64 bits differ.")
P("Near copies are joined into groups with a union-find structure, and a whole group goes to one split. The target share is 80% training, 10% validation and 10% test. Our starting weights had already seen the COCO training images, so COCO validation and test images come only from its 2017 validation part.")
P("When 9,306 images were added for the last training stage, the same check removed 50 near copies of validation images, 174 of training images, 23 of test images and 22 of banknote test images. The final overlap with the test sets is zero.")
T("Data splits", ["Split", "Images", "Use"], [
 ["Training", "102,052", "Learning. Listed 151,697 times in total, see Section 4.6"],
 ["Validation", "11,373", "Choosing limits and comparing models; 69,470 boxes"],
 ["Test, same sources", "5,849", "Locked, not read yet"],
 ["Test, other places and cameras", "1,755", "Locked, not read yet"],
 ["Test, VIDVIP pedestrian view", "3,044", "Locked, not read yet"],
 ["Test, text", "1,076", "Locked, not read yet"],
 ["Test, banknotes (two sets)", "535 and 485", "Locked, not read yet"]], [5.6, 3, 8], num=(1,))
H("4.5 Filling missing labels", 2)
P("Many training images show objects that their source never labelled. Without a fix, the model would learn that these objects are background. We used three larger models as teachers: YOLO26x trained on COCO, YOLO26x trained on Objects365, and YOLOE-26x, which finds objects from a text description. They label only the missing classes, and only in training images.")
BL("A teacher box needs a confidence of at least 0.5, or 0.6 for hole and table.", "It is dropped when it overlaps a real box of the same class by 0.6, or a real box of another class by 0.8.", "A teacher never labels the set it was trained on.")
F("fig_audit", "Checking teacher labels by eye|Green boxes are original labels and orange boxes were added by a teacher. The last picture shows a mistake that led to a stricter limit for table.", 15.6)
P("Checking also led to two corrections before the final stage. Raising the limits for lamp and plate removed 16,489 and 1,376 weak boxes. A second look at 17,264 car and truck boxes moved 143 from truck to car and 91 from car to truck.")
H("4.6 Class balance", 2)
P("The final training set has 738,844 boxes, but they are not spread evenly. The largest class, text, has 78 times as many boxes as the smallest, microwave. Street classes appear many times in one image, while a kitchen photo has one refrigerator.")
F("fig_class_boxes", "Training boxes per class|Original and teacher labels together, each image counted once.", 15.6)
P("The 9,306 added images raise dog, sofa, bed, cat and toilet to about 5,000 boxes each and add 2,503 real door boxes. We also list the 49,645 images of the first data set twice, so that the model does not forget its first 34 classes while it learns the new ones.")

# ------------------------------------------------------------------ 5
H("5. The object detector")
H("5.1 Network", 2)
P("YOLO26n has three parts. The backbone turns the picture into feature maps. The neck mixes fine and coarse maps. The head predicts a class and a box at each of 8,400 positions on three grids. Our exported model has about 2.4 million parameters, and the weight file is 5.4 MB.")
F("fig_detector", "Structure of the YOLO26n detector|The three grids have 6,400, 1,600 and 400 positions, 8,400 in total.")
P("Training lowers a weighted sum of three losses. The weights are the ones stored in our trained file:")
EQ("L = 7.5 L_{box} + 0.5 L_{cls} + 1.5 L_{L1}")
P("L_box measures how well the predicted and true boxes overlap, L_cls measures the class prediction, and L_L1 is the direct distance between the box sides. The overlap is the intersection over union (IoU):".replace("L_box", "The box loss").replace("L_cls", "the class loss").replace("L_L1", "the L1 loss"))
EQ("IoU = frac(area of A ∩ B;area of A ∪ B)")
NOTE("A correction to our earlier report.", "The previous version listed distribution focal loss (DFL) as the third term. YOLO26 does not use DFL. The L1 loss takes its place, and our training log confirms it.")
H("5.2 Input and augmentation", 2)
T("Training-time image changes", ["Change", "Setting", "Reason"], [
 ["Letterbox", "Long side to 640 pixels, grey padding", "Fixed input size, true shape"],
 ["Mosaic", "Four images in one, off for the last 5 epochs", "More objects and sizes per image"],
 ["Colour jitter (HSV)", "Hue 0.015, saturation 0.7, value 0.4", "Different light and white balance"],
 ["Shift and scale", "10% shift, scale range 0.5", "Objects at other places and sizes"],
 ["Horizontal flip", "Half of the images", "Left and right are equal"],
 ["Rotation, vertical flip, mixup", "Off", "Scenes stay upright and natural"]], [4.6, 6.4, 5.6])
H("5.3 Training in stages", 2)
P("Training from COCO weights in stages was cheaper than one long run, and each stage could be checked before the next one started. When classes were added, the trained part of the output layer was copied, so the old classes kept what they had learned.")
T("Training stages", ["Stage", "Classes", "Data", "Epochs", "Purpose"], [
 ["Pilot runs", "34", "15,000 images", "30 to 40", "Choose the start weights and input size"],
 ["Baseline A", "34", "50,646 images", "100", "First full model; about 9.6 hours"],
 ["v2 preview", "36", "Banknote and text added", "30", "Check that new classes can be added"],
 ["v2", "47", "About 92,700 images", "25 + 25", "Add 11 household classes"],
 ["**v3, final**", "47", "102,052 images", "20", "Better balance and cleaner labels"]], [2.6, 1.7, 4.4, 2.1, 5.8])
CODE("Listing 1. Settings of the final stage (training/configs/experiments/v3.yaml)", """
model.train(data="data_v3.yaml", epochs=20, imgsz=640, batch=64, seed=0,
            optimizer="MuSGD", lr0=0.002, lrf=0.05, momentum=0.9, weight_decay=0.0005,
            warmup_epochs=0.5, close_mosaic=5, mosaic=1.0, mixup=0.0,
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5)
""")
P("The last stage took 5.9 hours on the L4 GPU. Accuracy rises until about epoch 10 and then stays flat, and the best epoch is 14. The losses fall after epoch 15 because mosaic is switched off and the images become easier. That drop does not mean a better model, and the validation curve shows no gain from it.")
F("fig_training", "Final training stage, epoch by epoch|Values come from the training log stored inside the weight file.")

# ------------------------------------------------------------------ 6
H("6. Detector results")
H("6.1 How we measure", 2)
P("Precision is the share of reported boxes that are right. Recall is the share of real objects that are found:")
EQ("Precision = frac(TP;TP + FP)", "Recall = frac(TP;TP + FN)")
P("AP50 is the area under the precision and recall curve of one class when a box counts as right at an IoU of 0.50. mAP50 is the mean over the classes. mAP50-95 repeats this for ten IoU values from 0.50 to 0.95, so it also rewards tight boxes.")
P("Each class is scored only on images whose source labels that class completely. A detected door in a COCO image is not called an error, because COCO does not label doors. We set a full target for each class before looking at the final model: AP50 of at least 0.65, recall of at least 0.60 at 85% precision, and a false alarm in at most 1% of the images without that class.")
H("6.2 Overall result", 2)
TILES([("0.458", "mAP50"), ("0.324", "mAP50-95"), ("16 of 46", "measured classes with AP50 of 0.65 or more"), ("7 of 47", "classes that reach the full target")])
P("The log written during training gives 0.455 and 0.323 for the best epoch. The small difference comes from two separate evaluations of the same weights. We report the final evaluation. Tuk-tuk has no AP50 here, because no validation source labels it completely.")
P("Figure 10 shows every class. Three things explain most of the differences:", after=3, keep=True)
BL("**Size and shape.** Objects with a clear outline do best. Small or flat ones, such as book (0.108), remote (0.187) and bag (0.245), cover few pixels after the picture is reduced to 640 pixels.",
   "**False alarms.** Person, car and pole have a good AP50 but miss the target because they are reported too often in images without them. Pole does this in 12.4% of such images, person in 4.4% and car in 3.1%.",
   "**Label quality.** 86% of the lamp labels and 61% of the plate labels come from teachers. Lamp stays at 0.377.")
F("fig_ap50", "AP50 of the 46 measured classes|The seven blue classes also pass the recall and false-alarm conditions.", 15.8)
P("The **text** class finds 51.5% of text regions at 55.9% precision. This is below the 70% we wanted for both, so the program does not depend on it: the user can always start a reading by hand.")
H("6.3 Comparison with the first model", 2)
P("v3 knows 13 more classes than Baseline A. On the 34 classes they share, its mean AP50-95 is 0.0067 lower (95% interval 0.0029 to 0.0105). Bus (−0.054), motorcycle (−0.040) and sofa (−0.030) lost the most. We accepted this small loss because the new classes are useful in a home. Only banknote, among the new classes, reaches the full target.")
H("6.4 Confidence limits per class", 2)
P("One limit for all classes would be unfair, since the cost of a mistake differs. For safety classes we choose the highest limit that still finds 80% of the objects, or the best recall-weighted score (F2) when 80% cannot be reached. For the other classes we use the limit with the best F1 score. Pole is an exception: its limit was raised to 0.695 to keep false alarms at 3% or less.")
P("For example, person uses 0.12, stairs 0.105, car 0.28 and cat 0.55. Five classes are marked as not ready to be announced: hole, table, bag, book and text. The desktop program does not use this mark yet, so it can still name a hole or a book. It never goes below 0.25 for an object, which keeps the screen calm. Appendix A lists every class.")
H("6.5 Pilot experiments", 2)
P("Two choices were tested on 15,000 images before the long training. Starting from COCO weights gives 2.5 times the accuracy of random weights after the same 40 epochs. A larger input is more accurate but slower: 640 pixels gains 0.032 over 416 and takes about twice the time per epoch. We chose COCO weights and 640 pixels.")
F("fig_ablations", "Pilot experiments with 34 classes|These runs are short and use less data, so their values cannot be compared with the final model.")

# ------------------------------------------------------------------ 7
H("7. Reading Arabic and English text")
H("7.1 Approach", 2)
P("The text models are the released PaddleOCR models. We did not train them. Our work is the part around them: when to read, in which order to join the words, which language to trust, and when to stay silent.")
F("fig_ocr", "Text-reading steps|The two yellow steps can stop the reading.")
P("Each picture is read twice, once with the Arabic models and once with the English models. The reading with the higher mean confidence is kept. If its letters turn out to belong mostly to the other script, the other reading is used.")
H("7.2 Sharpness check", 2)
P("A blurred picture has weak edges. The Laplacian adds up the four neighbours of a pixel and subtracts four times the pixel, so it is large at edges and near zero in smooth areas. Its variance over the whole image is our sharpness value:")
EQ("sharpness = Var( I(x+1, y) + I(x−1, y) + I(x, y+1) + I(x, y−1) − 4 I(x, y) )")
P("A photo needs at least 60. Live frames need only 8, because a webcam frame is softer and the next frame comes quickly. In our photos the values run from 18 for the refused building to 1,239 for the town signs.")
CODE("Listing 2. Sharpness of an image (1_App/live_app/reader.py, shortened)", """
def sharpness(bgr):
    g = np.asarray(Image.fromarray(bgr[:, :, ::-1]).convert("L"), dtype=np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())
""")
H("7.3 Reading order", 2)
P("PaddleOCR returns boxes, not sentences. If the words are joined from left to right, an Arabic line comes out in the wrong order even when every word is right. Our step works on the box positions only:")
BL("Drop boxes with a confidence under 0.5.", "Sort the boxes from top to bottom. A box joins the current row when its centre is within 0.6 of the median box height from the row’s mean.", "Inside a row, sort from right to left for Arabic and from left to right for English.", style="List Number")
F("fig_reading_order", "Why the order matters|The six text boxes that PaddleOCR found on the detour sign, joined in two ways. The right-hand text means “Detour ahead after 200 metres”.")
CODE("Listing 3. Rows, then direction (1_App/live_app/reader.py, shortened)", """
med_h = np.median([b["h"] for b in boxes])
boxes.sort(key=lambda d: d["cy"])
rows, cur = [], []
for b in boxes:
    if cur and abs(b["cy"] - np.mean([c["cy"] for c in cur])) > 0.6 * med_h:
        rows.append(cur); cur = []          # too far down: start a new row
    cur.append(b)
rows.append(cur)
for row in rows:
    row.sort(key=lambda d: d["cx"], reverse=rtl)      # rtl is True for Arabic
""")
H("7.4 Results on our own pages", 2)
P("We tested 12 pages of our own, 7 in Arabic and 5 in English, against their correct text. The character error rate (CER) counts the substituted, missing and extra characters against the length N of the true text. The word error rate (WER) does the same with words. A value of 0 is perfect.")
EQ("CER = frac(S + D + I;N)")
F("fig_ocr_stages", "Error after each step on our 12 pages|English was almost perfect from the start. The reading-order step removes 64% of the Arabic character error.")
P("On one Arabic page the CER falls from 0.658 to 0.000: every letter was right, and only the order was wrong. Of the remaining error, most comes from one page where the text detector missed most of the text (CER 0.983). The other six Arabic pages have a mean CER of 0.031.")
P("That failed page has a mean confidence of 0.560, while every readable page has 0.882 or more. This gap is the reason for the confidence limit of 0.75. It separates the two groups on our pages, but twelve pages are too few to call it the best value.")
H("7.5 Test on outside data and the BERT experiment", 2)
P("To see whether the result holds elsewhere, we ran the same settings on 150 samples from KITAB-Bench [[kitab]], 50 from each of three parts. The gain from reading order depends on how many boxes an image has: 76% less error on the printed part, 34.5% on the scanned part and 3% on scene text, where most images hold a single word.")
F("fig_kitab", "Character error rate on 150 KITAB-Bench samples|Reading order helps wherever a sample has several boxes. BERT correction changes almost nothing.")
P("Step D uses AraBERT to replace doubtful words. The first version changed 8 words on our pages and only 1 change was right. After we fixed it, all 5 of its changes were right and the CER fell from 0.169 to 0.162. On the 100 printed and scanned benchmark samples, however, it improved 10 and damaged 9, and it made scene text slightly worse.")
NOTE("Decision.", "BERT correction is not used in the program. The gain on our own pages came from 5 words and did not repeat on outside data. The final notebook still contains the step in its last section, as part of the study.")

# ------------------------------------------------------------------ 8
H("8. The complete program")
H("8.1 Parts that run together", 2)
P("Reading text on the processor takes seconds, while the detector is fast. If both ran in one loop, the picture would freeze during every reading. The program is therefore split into parts that run side by side.")
F("fig_runtime", "Parts of the running program|The text reader has its own process and Python environment, so a crash or a slow reading does not stop the window.")
H("8.2 Linking text to an object", 2)
P("A text box belongs to an object when at least 70% of the text area lies inside the object box:")
EQ("overlap = frac(area of text box ∩ object box;area of text box) ≥ 0.70")
P("If several objects pass, the smallest one wins. A sign on a bus is then linked to the sign, not to the bus. Text outside every object is still read, as “I can see text: …”.")
CODE("Listing 4. The owner of a text box (1_App/live_app/reader.py, shortened)", """
def owner(poly, objects, overlap_min):
    p = np.array(poly, dtype=float)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    area, best = max((x1 - x0) * (y1 - y0), 1e-6), None
    for i, o in enumerate(objects):
        a, b, c, d = o["box"]
        inter = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        size = (c - a) * (d - b)
        if inter / area >= overlap_min and (best is None or size < best[0]):
            best = (size, i)              # keep the smallest object that fits
    return None if best is None else best[1]
""")
H("8.3 What is spoken", 2)
T("Speaking rules", ["Situation", "What the program says"], [
 ["Text on an object, confidence 0.75 or more", "“I can see a traffic sign with text STOP on it”"],
 ["Object without readable text", "“I can see a bus”"],
 ["Text found, confidence under 0.75", "“There is text I am not confident about.”"],
 ["Photo under the sharpness limit", "“The image is too blurry to read.”"],
 ["Nothing found", "“I cannot see any object or text I know.”"],
 ["Same thing again in live mode", "Silent for 30 seconds, or 90 seconds for the same text"]], [7, 9.6])
H("8.4 The window", 2)
P("The desktop program starts with a double-click on `AWPS-Vision.bat` and has four screens. The text it has read is shown large on a blue plate, like a road sign, so that a person with some sight can read it too.")
F("gui_photos", "Photos screen with the detour sign|The user can add photos, hear the answer again and save the results as pictures and a table.", 15)
T("The four screens", ["Screen", "What it does"], [
 ["Live camera", "Starts the webcam, shows boxes, reads when the detector sees text or when Space is pressed"],
 ["Photos", "Reads added photos, repeats the sentence, saves the results; six examples are included"],
 ["How it works", "Shows the six steps on the chosen photo, one at a time"],
 ["Results", "Shows the accuracy of each class and of the text test"]], [3.6, 13])
F("gui_blurry", "A refused photo|The program says why it refused and what to do. “Read it anyway” is there for a user who wants to try.", 12.6)
F("gui_results", "Results screen|The numbers are read from the same result files as this report.", 12.6)

# ------------------------------------------------------------------ 9
H("9. Testing the complete program")
H("9.1 Six photos on the laptop", 2)
P("The desktop program read these six photos on the project laptop on 26 December 2026, with the real detector and the real PaddleOCR models. They include good and bad cases on purpose.")
F("fig_results", "Six photos read on the laptop|White boxes are detected objects and yellow boxes are detected text.", 13.2)
T("Results of the six photos", ["Photo", "Objects found", "Text read", "Conf.", "Time"], [
 ["Detour sign", "Traffic sign 0.65", "أمامك تحويلة على بعد ٢٠٠ متر", "0.88", "17.2 s"],
 ["Bus", "Bus 0.88", "Name right: الجهاز المركزي للمحاسبات, and a small number", "0.91", "47.5 s"],
 ["Stop sign", "2 traffic signs, 0.93 and 0.91", "STOP; 4-WAY", "1.00", "27.7 s"],
 ["Town signs", "5 traffic signs, 2 cars", "Four signs right; “CITY OF WINCHESTER” read as “CITY WW W OF HW WINCHESTER”", "0.85 for the wrong one", "42.1 s"],
 ["Bank sign", "Traffic sign 0.32", "Read as بنك ناصر الأجتاعى, the true text is بنك ناصر الاجتماعى", "0.94", "32.3 s"],
 ["Faculty building", "None", "Refused, sharpness 18", "", "1.2 s"]], [2.7, 3.6, 6.3, 2.2, 1.8], size=9.5)
P("Two mistakes are useful to look at. On the town sign, the coat of arms between the words was read as letters. On the bank sign, one letter is missing, yet the confidence is 0.94. A high confidence therefore does not prove that every letter is right. The shop sign was also called a traffic sign, because the model has no class for shop signs.")
H("9.2 Twenty-six photos in Colab", 2)
P("On 25 December 2026 we ran the final notebook on 26 new photos: signs, labels, book covers, screens and shop fronts. It finished all of them without a program error. For 22 of them the true text is written down.")
T("Result of the 26-photo test", ["Measure", "Result"], [
 ["Photos finished without a program error", "26 of 26"],
 ["Refused as too blurry, of the 22 with true text", "4"],
 ["Words right in the other 18, Arabic", "75 of 86 (87%)"],
 ["Words right in the other 18, English", "100 of 120 (83%)"],
 ["Words right in the other 18, all", "**175 of 206 (85%)**"],
 ["Time per photo on the T4 GPU", "50.5 s for the first, then mostly 0.4 to 2 s"]], [8, 8.6])
P("Word order is not counted in this test, and the four refused photos are not in the 85%. When we lowered the sharpness limit to 8, two of the four were read correctly, one partly and one stayed below the confidence limit. The limit of 60 is therefore too strict for some photos. Other common errors were decorative letters, pages with several columns, and objects without a fitting class.")
H("9.3 Speed", 2)
T("Measured times on the laptop", ["Action", "Time"], [
 ["Program start until ready", "30 to 37 s (95 s the very first time)"],
 ["New photo, detection and reading", "17 to 48 s"],
 ["Photo that was read before", "At once, from the saved result"],
 ["Live view with a test video", "24 frames per second"],
 ["Live reading", "about 14 s"]], [8.6, 8])
P("Reading is slow because PaddleOCR runs on the processor and every picture is read in two languages. On the Colab GPU the same work took about a second for most photos, so moving the text reader to the laptop’s GPU is the clearest way to speed it up.")
H("9.4 Software tests", 2)
T("Automatic tests, run again for this report", ["Tests", "Passed", "Note"], [
 ["Detector and data code", "53 of 54", "One test finds empty fields in the list of data sources"],
 ["Reading rules (live app)", "5 of 5", "Order, language choice, text and object link"],
 ["Desktop program", "4 of 4", "Sentences, refusals, saving, access only from its own window"]], [5, 2.4, 9.2])
H("9.5 What was not tested", 2)
BL("A live run with the real webcam. The picture was black in our one recorded attempt.",
   "Listening to the voice. The sentences are sent to the Windows voices, but this was not checked by ear.",
   "Installing on a second computer, and use by a person with low vision. The second is needed before anyone relies on the program.")

# ------------------------------------------------------------------ 10
H("10. Discussion")
H("10.1 What changed from the plan", 2)
P("The earlier version of this report was partly a plan. Some choices changed when we measured or built them:")
T("Plan and final system", ["Planned", "Built", "Reason"], [
 ["Fine-tune the Arabic and English readers", "Ready models, no training", "64% of the Arabic error was word order, which needs no training"],
 ["4K camera and crops from the 4K frame", "Photos and a 1920 × 1080 webcam", "The 4K camera was not available for the text study"],
 ["BERT-based reader if better", "Tested, not used", "No gain on outside data"],
 ["Neural voices (Piper)", "Windows voices", "Already on the laptop, offline and Arabic; a second small app has Piper"],
 ["Text reader on the GPU", "On the processor", "Simpler setup; slower"]], [5.2, 5, 6.4])
H("10.2 Limitations", 2)
BL("**Validation numbers only.** The confidence limits were chosen on the same images that give the reported accuracy, so results on new images may be lower.",
   "**Weak classes.** 30 of the 46 measured classes are under an AP50 of 0.65. Hole, an important one for safety, is at 0.403, so the program misses many holes and must not be used to find them.",
   "**Small text tests.** An error rate from 12 pages or 22 photos can change a lot with other pictures.",
   "**Confidence is not certainty.** The bank sign shows a wrong word at 0.94.",
   "**Simple page layout.** The reading order assumes one column.",
   "**Speed.** A reading takes 17 to 48 seconds on the laptop, too slow for text that is needed at once.")
NOTE("Safety.", "AWPS-Vision gives extra information. It does not replace a white cane, a guide dog or a person’s own care when crossing a street.", SAND, "E0A100")
H("10.3 Privacy, licences and fair use", 2)
BL("After setup, pictures stay on the laptop. The page is served only to the program’s own window.",
   "The program remembers photos and readings on the disk, so saved photos should be removed before the folder is given to someone else.",
   "Data sources and licences are listed in `2_Detector/code/datasets/registry.yaml`; a few entries still have empty fields. Some sources, such as VIDVIP and Objects365, allow only research or academic use, so the trained model should be used in the same way.",
   "The program does not identify people. It only says that a person is there.")
H("10.4 Next steps", 2)
BL("Read the locked test sets once and report the result, whatever it is.", "Confirm the webcam and the voice on the laptop, then test with real users.", "Run PaddleOCR on the GPU and measure the time again.", "Stop the program from naming the five classes that are not ready.", "Choose the sharpness limit from more photos. Our test suggests a value between 8 and 60.", "Add page-layout analysis for several columns.", "Collect more real images of hole, traffic sign and small household objects.", style="List Number")

H("11. Conclusion", new_page=False)
P("We built a complete image-processing system that turns a picture into a spoken sentence. It includes a careful data pipeline, a trained detector for 47 classes, a bilingual text reader, a rule that links text to objects, and a desktop program that joins them.")
P("The strongest lesson came from measuring each step on its own. The largest improvement in Arabic reading was a short sorting step, not a bigger model, and the language model that seemed helpful on our own pages did not help on outside data. The detector is dependable for a limited group of large objects and still weak for small ones. The next honest step is the locked test, followed by a live trial with real users.")

# ------------------------------------------------------------------ references
H("References")
ref_at = doc.add_paragraph()._p

# ------------------------------------------------------------------ appendices
H("Appendix A. All 47 classes")
P("“Boxes” are training boxes. “R@P85” is the recall at 85% precision. “FA” is the share of images without the class where it is wrongly reported, at that same setting. “Limit” is the chosen confidence limit. A dash means that no value could be measured. Classes marked “not ready” did not pass our rules, although the desktop program can still show them.", size=10)
R2 = HERE / "data"
rows = json.loads((R2 / "class_rows.json").read_text()); thr = json.loads((R2 / "limits.json").read_text()); boxes = json.loads((R2 / "boxes.json").read_text())
out = []
for r in rows:
    n = r[1]; c = thr[n]; f = r[5]
    out.append([r[0], n.replace("_", " "), f"{boxes[n]:,}", f"{int(r[2]):,}" if r[2] != "0" else "–", r[3].replace("-", "–"), r[4].replace("-", "–"), "–" if f == "-" else f"{float(f)*100:.1f}%", ("–" if c[0] is None else f"{c[0]:.3f}") + ("" if c[1] else ", not ready"), "Yes" if r[6] == "yes" else "No"])
T("Results and confidence limit of every class (v3, validation)", ["ID", "Class", "Boxes", "Val. objects", "AP50", "R@P85", "FA", "Limit", "Full target"], out, [1, 2.8, 1.9, 1.9, 1.4, 1.5, 1.5, 3.1, 1.5], size=8.5, num=(2, 3, 4, 5, 6), top=6)
H("Appendix B. Program settings")
T("Main settings (1_App/live_app/config.json)", ["Setting", "Value", "Meaning"], [
 ["camera", "1920 × 1080", "Requested webcam size"], ["object_conf_min", "0.25", "Lowest confidence for any object"], ["text_box_conf", "0.23", "Text box that starts a live reading"],
 ["sharpness_min", "60", "Sharpness limit for photos"], ["live_sharpness_min", "8", "Sharpness limit for live frames"], ["box_conf_min", "0.5", "Lowest confidence of one text box"], ["conf_gate", "0.75", "Lowest mean confidence for speaking"],
 ["conf_prefer", "0.9", "In live mode, an English reading this sure skips the Arabic pass"], ["overlap_min", "0.7", "Share of the text that must lie in the object"], ["photo_shrink_to", "1600", "Longest side of a photo, in pixels"], ["photo_max_side", "1280", "Longest side for text detection in photos"], ["live_max_side", "736", "Longest side for text detection in live frames"],
 ["timeout_s", "120", "Seconds before the text reader is restarted"], ["repeat_after_s", "30", "Seconds before an object is named again"], ["repeat_text_after_s", "90", "Seconds before the same text is read again"]], [4.4, 3, 9.2])
H("Appendix C. How to run the program")
BL("Install Python 3.11 on Windows.", "Double-click `1_App\\live_app\\setup.bat` once. It needs internet to download the packages.", "Double-click `1_App\\desktop_app\\AWPS-Vision.bat`. The first start downloads the text models and takes longer.", "Open **Photos** and choose one of the six examples, or add your own photo.", "For Arabic speech, install the Windows Arabic voice.", style="List Number")
T("Contents of the AWPS_Vision folder", ["Folder", "Contents"], [
 ["1_App\\desktop_app", "The desktop program with four screens"], ["1_App\\live_app", "Detector, text reader, matching and speech used by the desktop program; also runs alone"], ["1_App\\press_space_app", "A second, smaller version with Piper voices; not tried with the real text models on a laptop"],
 ["2_Detector\\model", "Trained weights (best.pt), ONNX copy, class names and limits"], ["2_Detector\\code", "Data pipeline, training, evaluation and tests"], ["2_Detector\\results", "Accuracy tables of all training stages"],
 ["3_OCR\\notebooks", "Final notebook with the text study and the joined system"], ["3_OCR\\colab_run_2026-12-25", "The 26-photo run with photos and results"], ["4_Report", "This report, the earlier version, and the figures"]], [5.6, 11])
q = P("The same folder is on GitHub: ", after=6); LINK(q, REPO)
P("To check that the model file is the one described here, compare its SHA-256 value:", after=3, keep=True)
P("`2501d536dd62b37c29b6ca0ccee2415c5ded6862944274136845a74aadc7575d`")

# ------------------------------------------------------------------ fill the indexes and references
for i, k in enumerate(refs_used):
    q = doc.add_paragraph(); ref_at.addprevious(q._p)
    q.paragraph_format.left_indent, q.paragraph_format.first_line_indent = Cm(.9), Cm(-.9)
    q.paragraph_format.tab_stops.add_tab_stop(Cm(.9)); q.paragraph_format.space_after = Pt(5)
    run(q, f"[{i+1}]\t", size=10, color=BLUE, bold=True); run(q, REFS[k], size=10)
print("unused refs:", [k for k in REFS if k not in refs_used])
index_block(toc_at, 'TOC \\o "1-2" \\h \\z \\u', [(t, n, f"toc {l}") for l, t, n in heads], None)
index_block(lof_at, 'TOC \\h \\z \\c "Figure"', [(f"{a}  {b}", n, None) for a, b, n in caps["Figure"]], "table of figures")
index_block(lot_at, 'TOC \\h \\z \\c "Table"', [(f"{a}  {b}", n, None) for a, b, n in caps["Table"]], "table of figures")
for at in (toc_at, lof_at, lot_at, ref_at): at.getparent().remove(at)
(HERE / "index.json").write_text(json.dumps({"heads": heads, "caps": caps}))
tidy()
doc.save(HERE / "AWPS-Vision_Final_Report.docx")
