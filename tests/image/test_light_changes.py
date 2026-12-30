import numpy as np

from prevu.image.light_changes import redden_centre
from prevu.image.skin_color import measure_skin_color


def test_only_the_centre_becomes_redder():
    skin = np.full((40, 60, 3), [0.8, 0.6, 0.5])

    changed = redden_centre(skin, 0.25)

    assert measure_skin_color(changed[15:25, 25:35]).redness > (
        measure_skin_color(skin).redness + 5
    )
    np.testing.assert_allclose(changed[0, 0], skin[0, 0], atol=1 / 255)
