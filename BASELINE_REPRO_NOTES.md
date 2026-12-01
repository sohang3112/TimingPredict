Ran on CPU-only Ubuntu laptop:

```bash
$ TIMINGPREDICT_DEVICE=cpu python3 train_gnn.py --test_iter 15799 --checkpoint 08_atcd_specul
======= Training dataset ======
blabla          r2 0.96157, time 1.61566
usb_cdc_core    r2 0.97505, time 0.28768
BM64            r2 0.97664, time 0.96643
salsa20         r2 0.96240, time 2.19971
aes128          r2 0.82668, time 5.50783
wbqspiflash     r2 0.97214, time 0.54565
cic_decimator   r2 0.98398, time 0.35661
aes256          r2 0.84876, time 8.75912
des             r2 0.99221, time 1.70818
aes_cipher      r2 0.98245, time 1.56879
picorv32a       r2 0.96875, time 2.29713
zipdiv          r2 0.97526, time 0.30689
genericfir      r2 0.88580, time 1.07075
usb             r2 0.97840, time 0.18455
======= Test dataset ======
jpeg_encoder    r2 0.88197, time 7.03886
usbf_device     r2 0.92518, time 1.64531
aes192          r2 0.86051, time 5.57537
xtea            r2 0.91354, time 0.42325
spm             r2 0.89751, time 0.06988
y_huff          r2 0.92559, time 1.02214
synth_ram       r2 0.86560, time 0.49526
======= Training dataset ======
blabla          0.9918017715315519
usb_cdc_core    0.9891109797193154
BM64            0.9899738647095849
salsa20         0.9863005283845713
aes128          0.9769518131749724
wbqspiflash     0.9944186792888843
cic_decimator   0.9945630950728735
aes256          0.9790388506651614
des             0.9802068676383758
aes_cipher      0.975202629213141
picorv32a       0.9865407321472859
zipdiv          0.995735521474837
genericfir      0.9818952091942124
usb             0.9961753370809123
======= Test dataset ======
jpeg_encoder    0.9739498697103782
usbf_device     0.9675994750498272
aes192          0.9691181876695972
xtea            0.9467523835917069
spm             0.9184134422438889
y_huff          0.9663926312920587
synth_ram       0.9439046969837039
```