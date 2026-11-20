"""Reference database. Venue details checked against Crossref where a DOI exists; conference papers
without a DOI are given by venue, year and volume only (no guessed page numbers)."""

def A(s):
    """'Howard A; Sandler M' -> list of (surname, initials)"""
    out = []
    for p in s.split(";"):
        p = p.strip()
        sur, ini = p.rsplit(" ", 1)
        out.append((sur, ini))
    return out

R = {
 "howard2019": dict(au=A("Howard A; Sandler M; Chu G; Chen LC; Chen B; Tan M; Wang W; Zhu Y; Pang R; Vasudevan V; Le QV; Adam H"),
    t="Searching for MobileNetV3", k="conf", v="Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)", y=2019, pg="1314-1324", doi="10.1109/ICCV.2019.00140"),
 "ma2018": dict(au=A("Ma N; Zhang X; Zheng HT; Sun J"), t="ShuffleNet V2: practical guidelines for efficient CNN architecture design",
    k="conf", v="Computer Vision, ECCV 2018. Lecture Notes in Computer Science, vol 11218. Springer", y=2018, pg="122-138", doi="10.1007/978-3-030-01264-9_8"),
 "mehta2022": dict(au=A("Mehta S; Rastegari M"), t="MobileViT: light-weight, general-purpose, and mobile-friendly vision transformer",
    k="conf", v="International Conference on Learning Representations (ICLR)", y=2022),
 "hendrycks2019c": dict(au=A("Hendrycks D; Dietterich T"), t="Benchmarking neural network robustness to common corruptions and perturbations",
    k="conf", v="International Conference on Learning Representations (ICLR)", y=2019),
 "guo2017": dict(au=A("Guo C; Pleiss G; Sun Y; Weinberger KQ"), t="On calibration of modern neural networks", k="conf",
    v="Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70", y=2017),
 "ovadia2019": dict(au=A("Ovadia Y; Fertig E; Ren J; Nado Z; Sculley D; Nowozin S; Dillon JV; Lakshminarayanan B; Snoek J"),
    t="Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift", k="journal",
    v="Advances in Neural Information Processing Systems", y=2019, vol="32"),
 "kumar2022": dict(au=A("Kumar A; Raghunathan A; Jones R; Ma T; Liang P"), t="Fine-tuning can distort pretrained features and underperform out-of-distribution",
    k="conf", v="International Conference on Learning Representations (ICLR)", y=2022),
 "lee2023": dict(au=A("Lee Y; Chen AS; Tajwar F; Kumar A; Yao H; Liang P; Finn C"), t="Surgical fine-tuning improves adaptation to distribution shifts",
    k="conf", v="International Conference on Learning Representations (ICLR)", y=2023),
 "andreassen2022": dict(au=A("Andreassen A; Bahri Y; Neyshabur B; Roelofs R"), t="The evolution of out-of-distribution robustness throughout fine-tuning",
    k="journal", v="Transactions on Machine Learning Research", y=2022),
 "wortsman2022": dict(au=A("Wortsman M; Ilharco G; Kim JW; Li M; Kornblith S; Roelofs R; Gontijo Lopes R; Hajishirzi H; Farhadi A; Namkoong H; Schmidt L"),
    t="Robust fine-tuning of zero-shot models", k="conf", v="Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    y=2022, pg="7949-7961", doi="10.1109/CVPR52688.2022.00780"),
 "bai2021": dict(au=A("Bai Y; Mei J; Yuille AL; Xie C"), t="Are transformers more robust than CNNs?", k="journal",
    v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "hendrycks2020": dict(au=A("Hendrycks D; Mu N; Cubuk ED; Zoph B; Gilmer J; Lakshminarayanan B"),
    t="AugMix: a simple data processing method to improve robustness and uncertainty", k="conf", v="International Conference on Learning Representations (ICLR)", y=2020),
 "hendrycks2022": dict(au=A("Hendrycks D; Zou A; Mazeika M; Tang L; Li B; Song D; Steinhardt J"), t="PixMix: dreamlike pictures comprehensively improve safety measures",
    k="conf", v="Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)", y=2022, pg="16762-16771", doi="10.1109/CVPR52688.2022.01628"),
 "mintun2021": dict(au=A("Mintun E; Kirillov A; Xie S"), t="On interaction between augmentations and corruptions in natural corruption robustness",
    k="journal", v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "yin2019": dict(au=A("Yin D; Gontijo Lopes R; Shlens J; Cubuk ED; Gilmer J"), t="A Fourier perspective on model robustness in computer vision",
    k="journal", v="Advances in Neural Information Processing Systems", y=2019, vol="32"),
 "geirhos2019": dict(au=A("Geirhos R; Rubisch P; Michaelis C; Bethge M; Wichmann FA; Brendel W"),
    t="ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness", k="conf",
    v="International Conference on Learning Representations (ICLR)", y=2019),
 "geirhos2021": dict(au=A("Geirhos R; Narayanappa K; Mitzkus B; Thieringer T; Bethge M; Wichmann FA; Brendel W"),
    t="Partial success in closing the gap between human and machine vision", k="journal", v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "minderer2021": dict(au=A("Minderer M; Djolonga J; Romijnders R; Hubis F; Zhai X; Houlsby N; Tran D; Lucic M"), t="Revisiting the calibration of modern neural networks",
    k="journal", v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "liu2022margin": dict(au=A("Liu B; Ben Ayed I; Galdran A; Dolz J"), t="The devil is in the margin: margin-based label smoothing for network calibration",
    k="conf", v="Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)", y=2022, pg="80-88", doi="10.1109/CVPR52688.2022.00018"),
 "tomani2022": dict(au=A("Tomani C; Cremers D; Buettner F"), t="Parameterized temperature scaling for boosting the expressive power in post-hoc uncertainty calibration",
    k="conf", v="Computer Vision, ECCV 2022. Lecture Notes in Computer Science. Springer", y=2022, pg="555-569", doi="10.1007/978-3-031-19778-9_32"),
 "hendrycks2017": dict(au=A("Hendrycks D; Gimpel K"), t="A baseline for detecting misclassified and out-of-distribution examples in neural networks",
    k="conf", v="International Conference on Learning Representations (ICLR)", y=2017),
 "liu2020energy": dict(au=A("Liu W; Wang X; Owens JD; Li Y"), t="Energy-based out-of-distribution detection", k="journal",
    v="Advances in Neural Information Processing Systems", y=2020, vol="33"),
 "kornblith2019cka": dict(au=A("Kornblith S; Norouzi M; Lee H; Hinton G"), t="Similarity of neural network representations revisited", k="conf",
    v="Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97", y=2019),
 "raghu2021": dict(au=A("Raghu M; Unterthiner T; Kornblith S; Zhang C; Dosovitskiy A"), t="Do vision transformers see like convolutional neural networks?",
    k="journal", v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "paul2022": dict(au=A("Paul S; Chen PY"), t="Vision transformers are robust learners", k="journal",
    v="Proceedings of the AAAI Conference on Artificial Intelligence", y=2022, vol="36", iss="2", pg="2071-2081", doi="10.1609/aaai.v36i2.20103"),
 "deng2009": dict(au=A("Deng J; Dong W; Socher R; Li LJ; Li K; Fei-Fei L"), t="ImageNet: a large-scale hierarchical image database", k="conf",
    v="Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)", y=2009, pg="248-255", doi="10.1109/CVPR.2009.5206848"),
 "krizhevsky2009": dict(au=A("Krizhevsky A"), t="Learning multiple layers of features from tiny images", k="report", v="Technical Report, University of Toronto", y=2009),
 "netzer2011": dict(au=A("Netzer Y; Wang T; Coates A; Bissacco A; Wu B; Ng AY"), t="Reading digits in natural images with unsupervised feature learning",
    k="conf", v="NIPS Workshop on Deep Learning and Unsupervised Feature Learning", y=2011),
 "cimpoi2014": dict(au=A("Cimpoi M; Maji S; Kokkinos I; Mohamed S; Vedaldi A"), t="Describing textures in the wild", k="conf",
    v="Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)", y=2014, pg="3606-3613", doi="10.1109/CVPR.2014.461"),
 "le2015": dict(au=A("Le Y; Yang X"), t="Tiny ImageNet visual recognition challenge", k="report", v="CS 231N course report, Stanford University", y=2015),
 "loh2019": dict(au=A("Loh YP; Chan CS"), t="Getting to know low-light images with the Exclusively Dark dataset", k="journal",
    v="Computer Vision and Image Understanding", y=2019, vol="178", pg="30-42", doi="10.1016/j.cviu.2018.10.010"),
 "loshchilov2019": dict(au=A("Loshchilov I; Hutter F"), t="Decoupled weight decay regularization", k="conf", v="International Conference on Learning Representations (ICLR)", y=2019),
 "smith2019": dict(au=A("Smith LN; Topin N"), t="Super-convergence: very fast training of neural networks using large learning rates", k="conf",
    v="Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications. Proceedings of SPIE, vol 11006", y=2019, doi="10.1117/12.2520589"),
 "wallace1992": dict(au=A("Wallace GK"), t="The JPEG still picture compression standard", k="journal", v="IEEE Transactions on Consumer Electronics",
    y=1992, vol="38", iss="1", pg="xviii-xxxiv", doi="10.1109/30.125072"),
 "davies1979": dict(au=A("Davies DL; Bouldin DW"), t="A cluster separation measure", k="journal", v="IEEE Transactions on Pattern Analysis and Machine Intelligence",
    y=1979, vol="PAMI-1", iss="2", pg="224-227", doi="10.1109/TPAMI.1979.4766909"),
 "vandermaaten2008": dict(au=A("van der Maaten L; Hinton G"), t="Visualizing data using t-SNE", k="journal", v="Journal of Machine Learning Research",
    y=2008, vol="9", pg="2579-2605"),
 # new references
 "hendrycks2019pre": dict(au=A("Hendrycks D; Lee K; Mazeika M"), t="Using pre-training can improve model robustness and uncertainty", k="conf",
    v="Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97", y=2019),
 "he2019": dict(au=A("He K; Girshick R; Dollar P"), t="Rethinking ImageNet pre-training", k="conf",
    v="Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)", y=2019, pg="4917-4926", doi="10.1109/ICCV.2019.00502"),
 "kornblith2019transfer": dict(au=A("Kornblith S; Shlens J; Le QV"), t="Do better ImageNet models transfer better?", k="conf",
    v="Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)", y=2019, pg="2656-2666", doi="10.1109/CVPR.2019.00277"),
 "taori2020": dict(au=A("Taori R; Dave A; Shankar V; Carlini N; Recht B; Schmidt L"), t="Measuring robustness to natural distribution shifts in image classification",
    k="journal", v="Advances in Neural Information Processing Systems", y=2020, vol="33"),
 "recht2019": dict(au=A("Recht B; Roelofs R; Schmidt L; Shankar V"), t="Do ImageNet classifiers generalize to ImageNet?", k="conf",
    v="Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97", y=2019),
 "stallkamp2012": dict(au=A("Stallkamp J; Schlipsing M; Salmen J; Igel C"), t="Man vs. computer: benchmarking machine learning algorithms for traffic sign recognition",
    k="journal", v="Neural Networks", y=2012, vol="32", pg="323-332", doi="10.1016/j.neunet.2012.02.016"),
 "bossard2014": dict(au=A("Bossard L; Guillaumin M; Van Gool L"), t="Food-101: mining discriminative components with random forests", k="conf",
    v="Computer Vision, ECCV 2014. Lecture Notes in Computer Science, vol 8694. Springer", y=2014, pg="446-461", doi="10.1007/978-3-319-10599-4_29"),
 "huang2017": dict(au=A("Huang X; Belongie S"), t="Arbitrary style transfer in real-time with adaptive instance normalization", k="conf",
    v="Proceedings of the IEEE International Conference on Computer Vision (ICCV)", y=2017, pg="1510-1519", doi="10.1109/ICCV.2017.167"),
 "coates2011": dict(au=A("Coates A; Ng AY; Lee H"), t="An analysis of single-layer networks in unsupervised feature learning", k="conf",
    v="Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 15", y=2011),
 "bansal2021": dict(au=A("Bansal Y; Nakkiran P; Barak B"), t="Revisiting model stitching to compare neural representations", k="journal",
    v="Advances in Neural Information Processing Systems", y=2021, vol="34"),
 "ash2020": dict(au=A("Ash JT; Adams RP"), t="On warm-starting neural network training", k="journal", v="Advances in Neural Information Processing Systems", y=2020, vol="33"),
 "lakshminarayanan2017": dict(au=A("Lakshminarayanan B; Pritzel A; Blundell C"), t="Simple and scalable predictive uncertainty estimation using deep ensembles",
    k="journal", v="Advances in Neural Information Processing Systems", y=2017, vol="30"),
 "gal2016": dict(au=A("Gal Y; Ghahramani Z"), t="Dropout as a Bayesian approximation: representing model uncertainty in deep learning", k="conf",
    v="Proceedings of the 33rd International Conference on Machine Learning (ICML), PMLR 48", y=2016),
 "kumar2019": dict(au=A("Kumar A; Liang P; Ma T"), t="Verified uncertainty calibration", k="journal", v="Advances in Neural Information Processing Systems", y=2019, vol="32"),
 "foi2008": dict(au=A("Foi A; Trimeche M; Katkovnik V; Egiazarian K"), t="Practical Poissonian-Gaussian noise modeling and fitting for single-image raw-data",
    k="journal", v="IEEE Transactions on Image Processing", y=2008, vol="17", iss="10", pg="1737-1754", doi="10.1109/TIP.2008.2001399"),
 "holm1979": dict(au=A("Holm S"), t="A simple sequentially rejective multiple test procedure", k="journal", v="Scandinavian Journal of Statistics",
    y=1979, vol="6", iss="2", pg="65-70"),
 "efron1987": dict(au=A("Efron B"), t="Better bootstrap confidence intervals", k="journal", v="Journal of the American Statistical Association",
    y=1987, vol="82", iss="397", pg="171-185"),
 "field2007": dict(au=A("Field CA; Welsh AH"), t="Bootstrapping clustered data", k="journal", v="Journal of the Royal Statistical Society Series B: Statistical Methodology",
    y=2007, vol="69", iss="3", pg="369-390", doi="10.1111/j.1467-9868.2007.00593.x"),
 "schuirmann1987": dict(au=A("Schuirmann DJ"), t="A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability",
    k="journal", v="Journal of Pharmacokinetics and Biopharmaceutics", y=1987, vol="15", iss="6", pg="657-680", doi="10.1007/BF01068419"),
 # supporting information only
 "madry2018": dict(au=A("Madry A; Makelov A; Schmidt L; Tsipras D; Vladu A"), t="Towards deep learning models resistant to adversarial attacks", k="conf",
    v="International Conference on Learning Representations (ICLR)", y=2018),
 "goodfellow2015": dict(au=A("Goodfellow IJ; Shlens J; Szegedy C"), t="Explaining and harnessing adversarial examples", k="conf",
    v="International Conference on Learning Representations (ICLR)", y=2015),
}


def _dash(pg):
    return pg.replace("-", "–")


NLM = [
 ("Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition", "Proc IEEE/CVF Conf Comput Vis Pattern Recognit"),
 ("Proceedings of the IEEE/CVF International Conference on Computer Vision", "Proc IEEE/CVF Int Conf Comput Vis"),
 ("Proceedings of the IEEE International Conference on Computer Vision", "Proc IEEE Int Conf Comput Vis"),
 ("Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition", "Proc IEEE Conf Comput Vis Pattern Recognit"),
 ("International Conference on Learning Representations", "Int Conf Learn Represent"),
 ("Advances in Neural Information Processing Systems", "Adv Neural Inf Process Syst"),
 ("International Conference on Machine Learning", "Int Conf Mach Learn"),
 ("International Conference on Artificial Intelligence and Statistics", "Int Conf Artif Intell Stat"),
 ("Proceedings of the", "Proc"),
 ("Transactions on Machine Learning Research", "Trans Mach Learn Res"),
 ("IEEE Transactions on Pattern Analysis and Machine Intelligence", "IEEE Trans Pattern Anal Mach Intell"),
 ("IEEE Transactions on Image Processing", "IEEE Trans Image Process"),
 ("IEEE Transactions on Consumer Electronics", "IEEE Trans Consum Electron"),
 ("Computer Vision and Image Understanding", "Comput Vis Image Underst"),
 ("Journal of Machine Learning Research", "J Mach Learn Res"),
 ("Journal of the American Statistical Association", "J Am Stat Assoc"),
 ("Scandinavian Journal of Statistics", "Scand J Stat"),
 ("Journal of the Royal Statistical Society Series B: Statistical Methodology", "J R Stat Soc Series B Stat Methodol"),
 ("Journal of Pharmacokinetics and Biopharmaceutics", "J Pharmacokinet Biopharm"),
 ("AAAI Conference on Artificial Intelligence", "AAAI Conf Artif Intell"),
 ("Lecture Notes in Computer Science", "Lect Notes Comput Sci"),
 ("Neural Networks", "Neural Netw"),
]


def fmt_plos(r):
    r = dict(r); v = r["v"]
    for a, b in NLM:
        v = v.replace(a, b)
    r["v"] = v
    au = r["au"]
    names = [f"{s} {i.replace('.', '').replace(' ', '')}" for s, i in au]
    a = ", ".join(names[:6]) + (", et al." if len(names) > 6 else ".")
    t = r["t"].rstrip(".?") + ("?" if r["t"].endswith("?") else ".")
    k, v, y = r["k"], r["v"], r["y"]
    if k == "journal":
        s = f"{a} {t} {v}. {y}"
        if r.get("vol"):
            s += f";{r['vol']}"
            if r.get("iss"): s += f"({r['iss']})"
        if r.get("pg"): s += f":{_dash(r['pg'])}"
        s += "."
    elif k == "report":
        s = f"{a} {t} {v}; {y}."
    else:
        s = f"{a} {t} In: {v}; {y}."
        if r.get("pg"): s += f" pp. {_dash(r['pg'])}."
    if r.get("doi"): s += f" doi:{r['doi']}"
    return s


def fmt_orig(r):
    au = r["au"]
    names = [f"{s}, {i if i.endswith('.') else '.'.join(i) + '.'}" for s, i in au]
    a = ", ".join(names) + "."
    t = r["t"].rstrip(".?") + ("?" if r["t"].endswith("?") else ".")
    s = f"{a} {t} {r['v']}, {r['y']}"
    if r.get("vol"):
        s += f", vol. {r['vol']}"
        if r.get("iss"): s += f", no. {r['iss']}"
    if r.get("pg"): s += f", pp. {_dash(r['pg'])}"
    s += "."
    if r.get("doi"): s += f" doi:{r['doi']}"
    return s
