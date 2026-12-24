//! Lists that store each structure once, by the decision of an exact witness.
//!
//! A distance orders the comparisons, so the witness sees the most similar
//! stored structure first. The distance decides nothing: no radius separates
//! two structures, and a structure the witness does not know is new however
//! close it is.

use crate::descriptor_space::DescriptorError;
use crate::pes_exploration::ExactStructureWitness;

/// A structure that a list stores once.
pub(crate) trait Structure {
    /// Distance to `other`. Equal distances keep the order of admission.
    fn distance(&self, other: &Self) -> Result<f64, DescriptorError>;

    /// Whether `witness` takes both for one structure.
    fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool;
}

/// A minimum. A list keeps the lowest representative of each.
pub(crate) trait Minimum: Structure {
    /// Energy that decides which representative stays.
    fn energy(&self) -> f64;
}

/// Where a structure is among the stored ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Place {
    /// Index of the stored structure that is the same.
    pub(crate) same: Option<usize>,
    /// Distance of the nearest stored structure.
    pub(crate) nearest: Option<f64>,
}

/// Look for `candidate` among `stored`, the nearest first.
pub(crate) fn find<S, W>(stored: &[S], candidate: &S, witness: &W) -> Result<Place, DescriptorError>
where
    S: Structure,
    W: ExactStructureWitness + ?Sized,
{
    let mut order = stored
        .iter()
        .enumerate()
        .map(|(index, structure)| Ok((structure.distance(candidate)?, index)))
        .collect::<Result<Vec<_>, DescriptorError>>()?;
    order.sort_by(|left, right| left.0.total_cmp(&right.0));
    Ok(Place {
        same: order
            .iter()
            .map(|(_, index)| *index)
            .find(|&index| stored[index].is_same(candidate, witness)),
        nearest: order.first().map(|(distance, _)| *distance),
    })
}

/// Store `candidate`, or the lower of it and the stored minimum that is the
/// same. Returns the index of the minimum and what [`find`] saw before.
pub(crate) fn admit<M, W>(
    stored: &mut Vec<M>,
    candidate: M,
    witness: &W,
) -> Result<(usize, Place), DescriptorError>
where
    M: Minimum,
    W: ExactStructureWitness + ?Sized,
{
    let place = find(stored, &candidate, witness)?;
    let index = place.same.unwrap_or(stored.len());
    match stored.get_mut(index) {
        Some(known) if candidate.energy() < known.energy() => *known = candidate,
        Some(_) => {}
        None => stored.push(candidate),
    }
    Ok((index, place))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use ndarray::{ArrayView1, aview1};

    use super::*;

    /// A point on a line with an energy.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Mark(f64, f64);

    impl Structure for Mark {
        fn distance(&self, other: &Self) -> Result<f64, DescriptorError> {
            Ok((self.0 - other.0).abs())
        }

        fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool {
            witness.equivalent(aview1(&[self.0]), aview1(&[other.0]))
        }
    }

    impl Minimum for Mark {
        fn energy(&self) -> f64 {
            self.1
        }
    }

    fn within(width: f64) -> impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> bool {
        move |left: ArrayView1<f64>, right: ArrayView1<f64>| (left[0] - right[0]).abs() < width
    }

    #[test]
    fn the_witness_sees_the_nearest_structure_first() {
        let stored = [Mark(5.0, 0.0), Mark(-1.0, 0.0), Mark(1.0, 0.0)];
        let seen = RefCell::new(Vec::new());
        let witness = |left: ArrayView1<f64>, _: ArrayView1<f64>| {
            seen.borrow_mut().push(left[0]);
            left[0] == 5.0
        };
        let place = find(&stored, &Mark(0.0, 0.0), &witness).unwrap();
        assert_eq!(place.same, Some(0));
        assert_eq!(place.nearest, Some(1.0));
        // The two at the same distance keep the order they are stored in.
        assert_eq!(*seen.borrow(), [-1.0, 1.0, 5.0]);
    }

    #[test]
    fn a_near_structure_that_the_witness_refuses_is_new() {
        let mut stored = vec![Mark(0.0, 0.0)];
        let never = |_: ArrayView1<f64>, _: ArrayView1<f64>| false;
        let (index, place) = admit(&mut stored, Mark(0.0, -1.0), &never).unwrap();
        assert_eq!((index, place.same, place.nearest), (1, None, Some(0.0)));
        assert_eq!(stored.len(), 2);
    }

    #[test]
    fn the_lowest_representative_of_a_minimum_stays() {
        let mut stored = Vec::new();
        for (candidate, kept) in [
            (Mark(0.0, 1.0), Mark(0.0, 1.0)),
            (Mark(0.1, 2.0), Mark(0.0, 1.0)),
            (Mark(0.2, 0.5), Mark(0.2, 0.5)),
            (Mark(0.3, 0.5), Mark(0.2, 0.5)),
        ] {
            let (index, _) = admit(&mut stored, candidate, &within(1.0)).unwrap();
            assert_eq!(index, 0);
            assert_eq!(stored, [kept]);
        }
        let (index, place) = admit(&mut stored, Mark(9.0, 0.0), &within(1.0)).unwrap();
        assert_eq!((index, place.same), (1, None));
    }
}
