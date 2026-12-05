# pylint: disable=chained-comparison,c-extension-no-member
# pylint: disable=import-error
from __future__ import annotations
from pathlib import Path
import os.path
import logging

import numpy as np
import cv2
from shapely import affinity, clip_by_rect

from ocrd_utils import points_from_polygon
from ocrd_models.ocrd_page import (
    AlternativeImageType,
    BorderType,
    CoordsType,
    TextLineType,
    TextEquivType,
    TextRegionType,
    ImageRegionType,
    TableRegionType,
    SeparatorRegionType,
    PcGtsType,
    to_xml
)

from .utils import Region, TextRegion
from .utils.xml import create_page_xml, xml_reading_order
from .utils.counter import EynollahIdCounter
from .utils.contour import (
    contour2polygon,
    make_valid,
    ensure_polygon,
    join_polygons,
    bridge_polygons,
)


class EynollahXmlWriter:

    def __init__(
            self, *,
            dir_out: str | None,
            image_filename: str,
            image_width: int,
            image_height: int,
            pcgts: PcGtsType | None = None,
    ):
        self.logger = logging.getLogger('eynollah.writer')
        self.dir_out = dir_out
        self.image_filename = image_filename
        self.output_filename = os.path.join(self.dir_out or "", self.image_filename_stem) + ".xml"
        self.pcgts = pcgts
        self.image_height = image_height
        self.image_width = image_width
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.rot90 = False

    @property
    def image_filename_stem(self) -> str:
        return Path(Path(self.image_filename).name).stem

    def calculate_points(
            self, contour: np.ndarray,
            offset: list[int] | None = None,
            dilate: int = 0,
            open_holes: bool = False,
    ) -> str:
        poly = contour2polygon(contour, dilate=dilate, holes=open_holes)
        if offset is not None:
            poly = affinity.translate(poly, *offset)
        poly = affinity.scale(poly, xfact=1 / self.scale_x, yfact=1 / self.scale_y, origin=(0, 0))
        if self.rot90:
            # undo np.rot90 on input array to make consistent with original image
            poly = affinity.translate(affinity.rotate(poly, 90, origin=(0, 0)), self.image_width, 0)
        poly = make_valid(ensure_polygon(clip_by_rect(poly, 0, 0, self.image_width, self.image_height)))
        return points_from_polygon(poly.exterior.coords[:-1])

    def serialize_lines_in_region(
            self, text_region: TextRegionType,
            offset: list[int],
            counter: EynollahIdCounter,
            lines: list[Region],
    ) -> None:
        for line in lines:
            textline = TextLineType(
                id=counter.next_line_id,
                Coords=CoordsType(points=self.calculate_points(line.contour, offset, 5),
                                  conf=line.conf)
            )
            text_region.add_TextLine(textline)

    def write_pagexml(self, pcgts):
        self.logger.info("output filename: '%s'", self.output_filename)
        if img_alt := next(
                (img for img in pcgts.Page.AlternativeImage
                 if img.comments == "binarized"
                 and isinstance(img.filename, np.ndarray)), None):
            img_alt_filename = self.output_filename[:-4] + '.bin.png'
            cv2.imwrite(img_alt_filename, img_alt.filename)
            img_alt.filename = os.path.basename(img_alt_filename)
        with open(self.output_filename, 'w') as f:
            f.write(to_xml(pcgts))

    def build_pagexml(
        self,
        *,
        page: Region,
        img_bin: np.ndarray | None = None,
        num_col: int = 1,
        order_of_texts: list[int] = [], # ruff: ignore[B006] (safe here)
        textregions: list[TextRegion] = [], # ruff: ignore[B006] (safe here)
        textregions_h: list[TextRegion] = [], # ruff: ignore[B006] (safe here)
        images: list[Region] = [], # ruff: ignore[B006] (safe here)
        tables: list[Region] = [], # ruff: ignore[B006] (safe here)
        drop_caps: list[Region] = [], # ruff: ignore[B006] (safe here)
        marginals_left: list[TextRegion] = [], # ruff: ignore[B006] (safe here)
        marginals_right: list[TextRegion] = [], # ruff: ignore[B006] (safe here)
        seplines: list[Region] = [], # ruff: ignore[B006] (safe here)
    ):
        self.logger.debug('enter build_pagexml')
        if self.rot90:
            self.logger.info('images and coordinates were rotated by 90° during processing')
        def to180range(angle):
            return 180 - (180 - angle) % 360

        # create the file structure
        pcgts = self.pcgts if self.pcgts else create_page_xml(
            self.image_filename, self.image_height, self.image_width)
        pcgts.Metadata.Comments = "num_col %d" % num_col
        if img_bin is not None:
            if self.rot90:
                img_bin = np.rot90(img_bin, k=-1)
            img_alt = AlternativeImageType(filename=img_bin, # will be replaced later
                                           comments="binarized")
            pcgts.Page.add_AlternativeImage(img_alt)
        custom = "num_col:%d; " % num_col
        if self.rot90:
            # rot90: page had mostly regions with mostly vertical textlines,
            #        so input rotated CCW by 90° and re-run;
            #        but we cannot on principle tell CW or CCW apart;
            #        so this must be disambiguated by OCR afterwards
            # (by trying to rotate a few lines by 180° before recognition,
            #  and if this yields a consistent confidence boost, then
            #  adding 180° to Page/@orientation, reversing ReadingOrder and
            #  reversing order of lines within all regions before running
            #  recognition fully; finally, regardless, removing this tag)
            custom += 'maybe_upside_down: true; '
        pcgts.Page.set_custom('layout {%s} ' % custom)
        pcgts.Page.set_orientation(to180range(-page.skew - 90 * self.rot90))
        pcgts.Page.set_Border(BorderType(Coords=CoordsType(
            points=self.calculate_points(page.contour))))
        x, y, _, _ = cv2.boundingRect(page.contour)
        offset = [x, y]
        counter = EynollahIdCounter()
        if len(order_of_texts):
            xml_reading_order(pcgts.Page, order_of_texts)

        for region in textregions:
            textregion = TextRegionType(
                id=counter.next_region_id, type_='paragraph',
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf),
                orientation=to180range(-region.skew - 90 * self.rot90)
            )
            if abs(region.skew) > 45:
                # 45°: region had mostly vertical textlines,
                #      but we cannot on principle tell CW or CCW apart;
                #      so this must be disambiguated by OCR afterwards
                # (by trying to rotate a few lines by 180° before recognition,
                #  and if this yields a consistent confidence boost, then
                #  adding 180° to Region/@orientation, reversing order of lines
                #  within all regions before running recognition fully;
                #  finally, regardless, removing this tag)
                textregion.set_custom('layout {maybe_upside_down: true; }')
            self.serialize_lines_in_region(textregion, offset, counter, region.lines)
            pcgts.Page.add_TextRegion(textregion)

        for region in textregions_h:
            textregion = TextRegionType(
                id=counter.next_region_id, type_='heading',
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf),
                orientation=to180range(-region.skew - 90 * self.rot90)
            )
            if abs(region.skew) > 45:
                textregion.set_custom('layout {maybe_upside_down: true; }')
            self.serialize_lines_in_region(textregion, offset, counter, region.lines)
            pcgts.Page.add_TextRegion(textregion)

        for region in drop_caps:
            textregion = TextRegionType(
                id=counter.next_region_id, type_='drop-capital',
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf),
                orientation=to180range(-region.skew - 90 * self.rot90)
            )
            self.serialize_lines_in_region(textregion, offset, counter, [region])
            pcgts.Page.add_TextRegion(textregion)

        for region in marginals_left:
            textregion = TextRegionType(
                id=counter.next_region_id, type_='marginalia',
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf),
                orientation=to180range(-region.skew - 90 * self.rot90)
            )
            custom = "sub_type:margi_left; "
            if abs(region.skew) > 45:
                custom += 'maybe_upside_down: true; '
            textregion.set_custom('layout {%s} ' % custom)
            self.serialize_lines_in_region(textregion, offset, counter, region.lines)
            pcgts.Page.add_TextRegion(textregion)

        for region in marginals_right:
            textregion = TextRegionType(
                id=counter.next_region_id, type_='marginalia',
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf),
                orientation=to180range(-region.skew - 90 * self.rot90)
            )
            custom = "sub_type:margi_right; "
            if abs(region.skew) > 45:
                custom += 'maybe_upside_down: true; '
            textregion.set_custom('layout {%s} ' % custom)
            self.serialize_lines_in_region(textregion, offset, counter, region.lines)
            pcgts.Page.add_TextRegion(textregion)

        for region in tables:
            table = TableRegionType(
                id=counter.next_region_id,
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 6),
                                  conf=region.conf))
            if self.rot90:
                table.set_orientation(-90)
            pcgts.Page.add_TableRegion(table)

        for region in images:
            image = ImageRegionType(
                id=counter.next_region_id,
                Coords=CoordsType(points=self.calculate_points(region.contour, offset, 2),
                                  conf=region.conf))
            if self.rot90:
                image.set_orientation(-90)
            pcgts.Page.add_ImageRegion(image)

        for region in seplines:
            pcgts.Page.add_SeparatorRegion(
                SeparatorRegionType(
                    id=counter.next_region_id,
                    Coords=CoordsType(points=self.calculate_points(region.contour, offset, 2,
                                                                   open_holes=True),
                                      conf=region.conf)))

        return pcgts

