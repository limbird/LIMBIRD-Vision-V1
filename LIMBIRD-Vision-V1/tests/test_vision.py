from io import BytesIO
import unittest
from PIL import Image
from vision import counts, read_image, select

class EvaluationTests(unittest.TestCase):
    def test_threshold_inclusive(self):
        rows = [{"score":0.9, "label":"cup"}, {"score":0.8, "label":"mouse"},
                {"score":0.97, "label":"cup"}]
        self.assertEqual(counts(select(rows,0.9)), {"cup": 2})
        self.assertEqual(select(rows,1), [])
        self.assertEqual(len(select(rows,0)),3)

    def test_invalid_thresholds(self):
        for value in (-0.1,1.1,float("nan")):
            with self.assertRaises(ValueError):
                select([],value)

    def test_invalid_input(self):
        for data in (b"",b"not an image"):
            with self.assertRaises(ValueError):
                read_image(data)

    def test_orientation_and_metadata(self):
        buf = BytesIO()
        img = Image.new("RGB", (160,90))
        exif = img.getexif()
        exif[274] = 6
        img.save(buf,format="JPEG",exif=exif)
        result = read_image(buf.getvalue())
        self.assertEqual(result.size,(90,160))
        self.assertFalse(result.info)

    def test_small_and_unsupported(self):
        for fmt, size in [("PNG",(5,5)),("GIF",(100,100))]:
            buf = BytesIO()
            Image.new("RGB",size).save(buf,format=fmt)
            with self.assertRaises(ValueError):
                read_image(buf.getvalue())

if __name__ == "__main__":
    unittest.main()
